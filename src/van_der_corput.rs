//! Python-independent generation, with 53 fractional binary digits retained.
#[inline]
pub fn radical_inverse(n: u64) -> f64 {
    const SCALE: f64 = 1.0 / (1_u64 << 53) as f64;
    (n.reverse_bits() >> 11) as f64 * SCALE
}

#[derive(Debug, PartialEq)]
pub enum GenerateError {
    IndexOverflow,
    SizeOverflow,
    Allocation,
}

pub fn generate(n: usize, start: u64) -> Result<Vec<f64>, GenerateError> {
    if n > 0 {
        let offset = u64::try_from(n - 1).map_err(|_| GenerateError::IndexOverflow)?;
        start
            .checked_add(offset)
            .ok_or(GenerateError::IndexOverflow)?;
    }
    if n > (isize::MAX as usize) / std::mem::size_of::<f64>() {
        return Err(GenerateError::SizeOverflow);
    }
    let mut points = Vec::new();
    points
        .try_reserve_exact(n)
        .map_err(|_| GenerateError::Allocation)?;
    for i in 0..n {
        points.push(radical_inverse(start + i as u64));
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(mut n: u64) -> f64 {
        let mut result = 0.0;
        let mut weight = 0.5;
        for _ in 0..53 {
            result += (n & 1) as f64 * weight;
            n >>= 1;
            weight *= 0.5;
        }
        result
    }

    #[test]
    fn known_and_reference() {
        assert_eq!(
            generate(8, 0).unwrap(),
            [0., 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]
        );
        for n in (0..10000).chain([(1 << 53) - 1, 1 << 53, u64::MAX - 1, u64::MAX]) {
            let x = radical_inverse(n);
            assert_eq!(x, naive(n));
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn blocks_and_limits() {
        let mut blocks = generate(7, 3).unwrap();
        blocks.extend(generate(9, 10).unwrap());
        assert_eq!(blocks, generate(16, 3).unwrap());
        assert!(generate(0, u64::MAX).unwrap().is_empty());
        assert_eq!(generate(1, u64::MAX).unwrap(), [radical_inverse(u64::MAX)]);
        assert_eq!(generate(2, u64::MAX), Err(GenerateError::IndexOverflow));
        assert_eq!(generate(usize::MAX, 0), Err(GenerateError::SizeOverflow));
    }
}
