pub struct HierarchicalBitSet {
  levels: Vec<Box<[u64]>>, // levels[0] = leaves, last = single root word
  cap: usize,              // number of adressable bits
}

impl HierarchicalBitSet {
  pub fn new(cap: usize) -> Self {
    assert!(cap > 0);
    let mut levels = Vec::new();
    let mut bits = cap;
    loop {
      let words = bits.div_ceil(64);
      levels.push(vec![0u64; words].into_boxed_slice()); // zeroed alloc: lazily committed by the OS
      if words == 1 {
        break;
      }
      bits = words;
    }
    Self { levels, cap }
  }

  #[inline]
  pub fn capacity(&self) -> usize {
    self.cap
  }
  #[inline]
  pub fn is_empty(&self) -> bool {
    self.levels.last().unwrap()[0] == 0
  }
  #[inline]
  pub fn contains(&self, i: usize) -> bool {
    self.levels[0][i >> 6] & (1u64 << (i & 63)) != 0
  }
  #[inline]
  pub fn set(&mut self, mut i: usize) {
    debug_assert!(i < self.cap);
    for level in self.levels.iter_mut() {
      let w = i >> 6;
      let was_zero = level[w] == 0;
      level[w] |= 1u64 << (i & 63);
      if !was_zero {
        break;
      } // parent already knows this word is non-empty
      i = w;
    }
  }
  #[inline]
  pub fn clear(&mut self, mut i: usize) {
    debug_assert!(i < self.cap);
    for level in self.levels.iter_mut() {
      let w = i >> 6;
      level[w] &= !(1u64 << (i & 63));
      if level[w] != 0 {
        break;
      } // word still has bits; parent stays set
      i = w;
    }
  }
  // Lowest set bit with index >) 1
  #[inline]
  pub fn next_set(&self, mut i: usize) -> Option<usize> {
    let mut l = 0;
    while l < self.levels.len() {
      let w = i >> 6;
      if w >= self.levels[l].len() {
        return None;
      }
      let bits = self.levels[l][w] & (!0u64 << (i & 63));
      if bits != 0 {
        i = (w << 6) | bits.trailing_zeros() as usize;
        while l > 0 {
          l -= 1;
          i = (i << 6) | self.levels[l][i].trailing_zeros() as usize;
        }
        return Some(i);
      }
      i = w + 1;
      l += 1;
    }
    None
  }

  // Highest set bit with index <= i
  #[inline]
  pub fn prev_set(&self, mut i: usize) -> Option<usize> {
    debug_assert!(i < self.cap);
    let mut l = 0;
    while l < self.levels.len() {
      let w = i >> 6;
      let bits = self.levels[l][w] & (!0u64 >> (63 - (i & 63)));
      if bits != 0 {
        i = (w << 6) | (63 - bits.leading_zeros() as usize);
        while l > 0 {
          l -= 1;
          i = (i << 6) | (63 - self.levels[l][i].leading_zeros() as usize);
        }
        return Some(i);
      }
      if w == 0 {
        return None;
      }
      i = w - 1;
      l += 1
    }
    None
  }
  #[inline]
  pub fn first(&self) -> Option<usize> {
    self.next_set(0)
  }
  #[inline]
  pub fn last(&self) -> Option<usize> {
    self.prev_set(self.cap - 1)
  }
}
