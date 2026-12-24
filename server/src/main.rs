mod engine;
mod jobs;

use actix_cors::Cors;
use actix_web::{web, App, Error, HttpRequest, HttpResponse, HttpServer};
use actix_ws::Message;
use bytes::Bytes;
use futures_util::StreamExt;
use lob_proto::Control;
use tokio::sync::watch;

struct AppState {
  snap_rx: watch::Receiver<Bytes>,
  ctl_tx: crossbeam_channel::Sender<Control>,
  history: engine::History,
}

async fn ws(
  req: HttpRequest,
  body: web::Payload,
  st: web::Data<AppState>,
) -> Result<HttpResponse, Error> {
  let (res, mut session, mut incoming) = actix_ws::handle(&req, body)?;
  let mut rx = st.snap_rx.clone();
  let ctl = st.ctl_tx.clone();

  actix_web::rt::spawn(async move {
    loop {
      tokio::select! {
        changed = rx.changed() => {
          if changed.is_err() {break;}
          let bytes = rx.borrow_and_update().clone();
          if session.binary(bytes).await.is_err() {break;}
        }
        msg = incoming.next() => match msg {
          Some(Ok(Message::Binary(b))) => {
            if let Ok(c) = postcard::from_bytes::<Control>(&b) { let _ = ctl.send(c);}
          }
          Some(Ok(Message::Ping(p))) => {let _ = session.pong(&p).await;}
          Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break, _ => {}
        }
      }
    }
    let _ = session.close(None).await;
  });
  Ok(res)
}

async fn candles(st: web::Data<AppState>) -> actix_web::Result<HttpResponse> {
  let bytes = postcard::to_allocvec(&*st.history.read())
    .map_err(actix_web::error::ErrorInternalServerError)?;

  Ok(
    HttpResponse::Ok()
      .content_type("application/octet-stream")
      .body(bytes),
  )
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
  let (snap_tx, snap_rx) = watch::channel(Bytes::new());
  let (ctl_tx, ctl_rx) = crossbeam_channel::unbounded();
  let history: engine::History = Default::default();
  engine::spawn(snap_tx, ctl_rx, history.clone());

  let state = web::Data::new(AppState {
    snap_rx,
    ctl_tx,
    history,
  });
  let ml = web::Data::new(jobs::Jobs::default());
  HttpServer::new(move || {
    let cors = Cors::default()
      .allowed_origin_fn(|origin, _| {
        matches!(
          origin.to_str(),
          Ok("http://127.0.0.1:8080" | "http://localhost:8080")
        )
      })
      .allowed_methods(["GET", "POST"])
      .allow_any_header();
    App::new()
      .wrap(cors)
      .app_data(state.clone())
      .route("/ws", web::get().to(ws))
      .route("/candles", web::get().to(candles))
      .app_data(ml.clone())
      .configure(jobs::routes)
  })
  .bind(("127.0.0.1", 8081))?
  .run()
  .await
}
