
path <- file.choose()

df <- read.csv(path)
df <- read.csv(path, sep = "\t", header=FALSE)

summary(df)

sd(df$FVC_projection)
sd(df$LVC_projection)
sd(df$Nominal_projection)

library(dplyr)
df |> count(V2)
