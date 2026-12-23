pub mod hierarchical_bitset;
use hierarchical_bitset::HierarchicalBitSet;
use rustc_hash::FxHashMap;

pub type Price = u32;
pub type Quantity = u32;
pub type OrderId = u64;

const NIL: u32 = u32::MAX;
const DEAD: OrderId = u64::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
  Bid,
  Ask,
}

#[derive(Clone, Copy, Debug)]
pub enum Event {
  Trade {
    maker: OrderId,
    taker: OrderId,
    price: Price,
    quantity: Quantity,
    taker_side: Side,
  },
  Rested {
    id: OrderId,
    side: Side,
    price: Price,
    quantity: Quantity,
  },
  Cancelled {
    id: OrderId,
    side: Side,
    price: Price,
    quantity: Quantity,
  },
}

#[derive(Clone, Copy)]
struct Node {
  id: OrderId,
  price: Price,
  quantity: Quantity,
  side: Side,
  prev: u32,
  next: u32,
}

#[derive(Clone, Copy)]
struct Level {
  head: u32,
  tail: u32,
  total: u64,
}
const EMPTY: Level = Level {
  head: NIL,
  tail: NIL,
  total: 0,
};

pub struct Book {
  levels: Vec<Level>,
  bid_bits: HierarchicalBitSet,
  ask_bits: HierarchicalBitSet,
  nodes: Vec<Node>,
  free: u32,
  index: FxHashMap<OrderId, u32>,
}

impl Book {
  pub fn new(max_price: Price, order_capacity: usize) -> Self {
    let n = max_price as usize + 1;
    Self {
      levels: vec![EMPTY; n],
      bid_bits: HierarchicalBitSet::new(n),
      ask_bits: HierarchicalBitSet::new(n),
      nodes: Vec::with_capacity(order_capacity),
      free: NIL,
      index: FxHashMap::with_capacity_and_hasher(order_capacity, Default::default()),
    }
  }

  pub fn live_orders(&self) -> usize {
    self.index.len()
  }
  pub fn max_price(&self) -> Price {
    (self.levels.len() - 1) as Price
  }

  // public order entry

  pub fn limit(
    &mut self,
    id: OrderId,
    side: Side,
    price: Price,
    quantity: Quantity,
    out: &mut Vec<Event>,
  ) {
    let remainder = self.sweep(id, side, price, quantity, out);
    if remainder > 0 {
      self.rest(id, side, price, remainder, out)
    }
  }
  pub fn market(&mut self, id: OrderId, side: Side, quantity: Quantity, out: &mut Vec<Event>) {
    let limit = if side == Side::Bid {
      self.max_price()
    } else {
      0
    };
    self.sweep(id, side, limit, quantity, out);
  }
  pub fn cancel(&mut self, id: OrderId, out: &mut Vec<Event>) -> bool {
    match self.index.get(&id).copied() {
      Some(idx) => {
        let n = self.nodes[idx as usize];
        self.remove(idx);
        out.push(Event::Cancelled {
          id,
          side: n.side,
          price: n.price,
          quantity: n.quantity,
        });
        true
      }
      None => false,
    }
  }

  // matching

  fn sweep(
    &mut self,
    taker: OrderId,
    side: Side,
    limit: Price,
    mut quantity: Quantity,
    out: &mut Vec<Event>,
  ) -> Quantity {
    while quantity > 0 {
      let best = if side == Side::Bid {
        self.best_ask()
      } else {
        self.best_bid()
      };

      let Some(p) = best else { break };
      let crosses = if side == Side::Bid {
        p <= limit
      } else {
        p >= limit
      };
      if !crosses {
        break;
      }

      // Consume the FIFO at this level
      while quantity > 0 {
        let idx = self.levels[p as usize].head;
        if idx == NIL {
          break;
        }
        let (maker, mqty) = {
          let n = &self.nodes[idx as usize];
          (n.id, n.quantity)
        };
        let fill = quantity.min(mqty);
        out.push(Event::Trade {
          maker,
          taker,
          price: p,
          quantity: fill,
          taker_side: side,
        });
        quantity -= fill;
        if fill == mqty {
          self.remove(idx); // may update best_bid/best_ask
        } else {
          self.nodes[idx as usize].quantity -= fill;
          self.levels[p as usize].total -= fill as u64;
        }
      }
    }
    quantity
  }

  fn rest(
    &mut self,
    id: OrderId,
    side: Side,
    price: Price,
    quantity: Quantity,
    out: &mut Vec<Event>,
  ) {
    let idx = self.alloc(Node {
      id,
      price,
      quantity,
      side,
      prev: NIL,
      next: NIL,
    });
    let level = &mut self.levels[price as usize];
    if level.tail == NIL {
      level.head = idx;
    } else {
      self.nodes[level.tail as usize].next = idx;
      self.nodes[idx as usize].prev = level.tail
    }
    level.tail = idx;
    level.total += quantity as u64;

    match side {
      Side::Bid => {
        self.bid_bits.set(price as usize);
      }
      Side::Ask => {
        self.ask_bits.set(price as usize);
      }
    }
    self.index.insert(id, idx);
    out.push(Event::Rested {
      id,
      side,
      price,
      quantity,
    });
  }

  // Unlink an order from its level; O(1)
  fn remove(&mut self, idx: u32) {
    let n = self.nodes[idx as usize];
    let level = &mut self.levels[n.price as usize];
    if n.prev != NIL {
      self.nodes[n.prev as usize].next = n.next
    } else {
      level.head = n.next
    }
    if n.next != NIL {
      self.nodes[n.next as usize].prev = n.prev
    } else {
      level.tail = n.prev
    }
    level.total -= n.quantity as u64;
    let emptied = level.head == NIL;

    self.index.remove(&n.id);
    self.nodes[idx as usize].id = DEAD;
    self.nodes[idx as usize].next = self.free;
    self.free = idx;

    if emptied {
      self.level_emptied(n.side, n.price);
    }
  }

  fn level_emptied(&mut self, side: Side, price: Price) {
    match side {
      Side::Bid => {
        self.bid_bits.clear(price as usize);
      }
      Side::Ask => {
        self.ask_bits.clear(price as usize);
      }
    }
  }

  fn alloc(&mut self, n: Node) -> u32 {
    if self.free != NIL {
      let i = self.free;
      self.free = self.nodes[i as usize].next;
      self.nodes[i as usize] = n;
      i
    } else {
      self.nodes.push(n);
      (self.nodes.len() - 1) as u32
    }
  }

  // read-side helpers for snapshot and simulation
  pub fn depth(&self, side: Side, n: usize, out: &mut Vec<(Price, u64)>) {
    out.clear();
    match side {
      Side::Bid => {
        let mut current = self.best_bid();
        while let Some(p) = current {
          if out.len() == n {
            break;
          }
          out.push((p, self.levels[p as usize].total));
          current = if p == 0 {
            None
          } else {
            self.bid_bits.prev_set(p as usize - 1).map(|x| x as Price)
          };
        }
      }
      Side::Ask => {
        let mut current = self.best_ask();
        while let Some(p) = current {
          if out.len() == n {
            break;
          }
          out.push((p, self.levels[p as usize].total));
          current = self.ask_bits.next_set(p as usize + 1).map(|x| x as Price);
        }
      }
    }
  }

  // Uniformly sample a live order id via rejection sampling over the slab
  pub fn sample_live(&self, mut rand_u64: impl FnMut() -> u64) -> Option<OrderId> {
    if self.index.is_empty() {
      return None;
    }
    for _ in 0..16 {
      let i = (rand_u64() % self.nodes.len() as u64) as usize;
      let id = self.nodes[i].id;
      if id != DEAD {
        return Some(id);
      }
    }
    // sparse slab: scan from a random start so the cancel is not dropped
    // (slightly non-uniform, but only reached after 16 misses)
    let len = self.nodes.len();
    let start = (rand_u64() % len as u64) as usize;
    (0..len)
      .map(|k| self.nodes[(start + k) % len].id)
      .find(|&id| id != DEAD)
  }

  #[inline]
  pub fn best_bid(&self) -> Option<Price> {
    self.bid_bits.last().map(|p| p as Price)
  }
  #[inline]
  pub fn best_ask(&self) -> Option<Price> {
    self.ask_bits.first().map(|p| p as Price)
  }
}
