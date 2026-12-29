import MLX

extension MLXArray {
    /// Keeps the scores of `tokenIDs` in the scores of one next token, and gives every other token a score of minus infinity.
    ///
    /// Token IDs outside the vocabulary do not count. When none is left, the scores stay as they are, because a row without any possible token cannot be sampled.
    func keepingOnly(tokenIDs: some Sequence<Int>) -> MLXArray {
        let vocabularySize = dim(-1)
        let allowed = tokenIDs.filter { $0 >= 0 && $0 < vocabularySize }
        guard !allowed.isEmpty else { return self }
        let indices = MLXArray(allowed.map(UInt32.init))
        var masked = MLXArray.full([vocabularySize], values: MLXArray(-Float.infinity).asType(dtype))
        masked[indices] = reshaped(-1)[indices]
        return masked.reshaped(shape)
    }
}
