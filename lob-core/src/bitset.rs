struct BitSet {
  words: Vec<u64>,
}
impl BitSet {
  fn new(n: usize) -> Self {
    Self {
      words: vec![0; n / 64 + 1],
    }
  }
  #[inline]
  fn set(&mut self, i: usize) {
    self.words[i >> 6] |= 1u64 << (i & 63);
  }
  #[inline]
  fn clear(&mut self, i: usize) {
    self.words[i >> 6] &= !(1u64 << (i & 63));
  }

  // Lowest set bit at index >= i
  fn next_set(&self, i: usize) -> Option<usize> {
    let mut w = i >> 6;
    if w >= self.words.len() {
      return None;
    }
    let mut bits = self.words[w] & (!0u64 << (i & 63));
    loop {
      if bits != 0 {
        return Some((w << 6) + bits.trailing_zeros() as usize);
      }
      w += 1;
      if w >= self.words.len() {
        return None;
      }
      bits = self.words[w]
    }
  }

  // Highest set bit at index <= i
  fn prev_set(&self, i: usize) -> Option<usize> {
    let mut w = i >> 6;
    let mut bits = self.words[w] & (!0u64 >> (63 - (i & 63)));
    loop {
      if bits != 0 {
        return Some((w << 6) + 63 - bits.leading_zeros() as usize);
      };
      if w == 0 {
        return None;
      }
      w -= 1;
      bits = self.words[w];
    }
  }
}
