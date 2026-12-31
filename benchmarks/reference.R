args <- commandArgs(trailingOnly = TRUE)
n <- as.integer(args[1])
reps <- as.integer(args[2])
src <- file("stdin", "rb")
cuts <- readBin(src, "integer", 6, endian = "little")
x <- readBin(src, "integer", n, endian = "little")
y <- readBin(src, "integer", n, endian = "little")
arm <- readBin(src, "integer", n, size = 1, signed = FALSE)
close(src)
fit <- function() {
    key <- 8L * findInterval(x, cuts[1:3]) + 2L * findInterval(y, cuts[4:6]) + arm + 1L
    counts <- matrix(tabulate(key, 32), nrow = 2)
    ok <- counts[1, ] > 0 & counts[2, ] > 0
    lut <- rbind(ifelse(ok, counts[2, ] / counts[1, ], 0), as.numeric(ok))
    w <- lut[key]
    if (args[3] != "audit") return(w)
    result <- numeric(6)
    for (j in 1:2) {
        v <- if (j == 1) x else y
        means <- vars <- raw <- numeric(2)
        for (k in 1:2) {
            which_arm <- arm == k - 1
            a <- w[which_arm]
            b <- v[which_arm]
            raw[k] <- var(b)
            a <- a / sum(a)
            means[k] <- sum(a * b)
            vars[k] <- sum(a * (b - means[k])^2) / (1 - sum(a^2))
            result[k] <- 1 / sum(a^2)
        }
        result[2 * j + 1] <- diff(means) / sqrt(mean(raw))
        result[2 * j + 2] <- vars[2] / vars[1]
    }
    c(w, result)
}
samples <- numeric(12)
for (i in seq_len(12)) {
    start <- proc.time()[["elapsed"]]
    for (r in seq_len(reps)) w <- fit()
    samples[i] <- 1000 * (proc.time()[["elapsed"]] - start) / reps
}
writeBin(c(samples[4:12], w), args[4], endian = "little")
