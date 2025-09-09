#!/usr/bin/env Rscript
library(Matrix)
cat("Decompressing RDS file...\n")
system("gunzip -k GSM8452584_P1T1_umi_counts.RDS.gz")

cat("Reading RDS file...\n")
data <- readRDS("GSM8452584_P1T1_umi_counts.RDS")
cat("Data type:", class(data), "\n")
cat("Dimensions:", dim(data), "\n")
if (!inherits(data, "Matrix")) {
    cat("Converting to sparse matrix...\n")
    data <- as(data, "sparseMatrix")
}
cat("Writing MTX file...\n")
writeMM(data, "/home/sud/Documents/repos/F26/matdec/GSM8452584_P1T1_umi_counts.mtx")
cat("Compressing...\n")
system("gzip /home/sud/Documents/repos/F26/matdec/GSM8452584_P1T1_umi_counts.mtx")

cat("Conversion complete! Output: GSM8452584_P1T1_umi_counts.mtx.gz\n")
