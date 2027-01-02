//! The numbers of C++'s std::mt19937_64, and std::uniform_real_distribution<double>'s of them: what a seed of the planner's means.

#[derive(Clone)]
pub struct Mt64 { s: [u64; 312], at: usize }
impl Mt64 {
    pub fn new(seed: u64) -> Mt64 {
        let mut s = [seed; 312];
        for i in 1..312 { s[i] = (s[i - 1] ^ s[i - 1] >> 62).wrapping_mul(6364136223846793005).wrapping_add(i as u64); }
        Mt64 { s, at: 312 }
    }
    pub fn next(&mut self) -> u64 {
        if self.at == 312 {
            for i in 0..312 {
                let y = self.s[i] & 0xffff_ffff_8000_0000 | self.s[(i + 1) % 312] & 0x7fff_ffff;
                self.s[i] = self.s[(i + 156) % 312] ^ y >> 1 ^ if y & 1 > 0 { 0xb502_6f5a_a966_19e9 } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.s[self.at];
        self.at += 1;
        y ^= y >> 29 & 0x5555_5555_5555_5555;
        y ^= y << 17 & 0x71d6_7fff_eda6_0000;
        y ^= y << 37 & 0xfff7_eee0_0000_0000;
        y ^ y >> 43
    }
    /// In [0, 1).
    pub fn unit(&mut self) -> f64 { (self.next() as f64 / 18_446_744_073_709_551_616.0).min(1f64.next_down()) }
}

#[cfg(test)]
mod tests {
    /// The 10000th number of a default-constructed one, as the C++ standard gives it.
    #[test]
    fn as_the_standard_has_them() {
        let mut m = super::Mt64::new(5489);
        assert_eq!((0..10000).map(|_| m.next()).last(), Some(9981545732273789042));
    }
}
