# https://www.datanovia.com/en/lessons/t-test-assumptions/paired-t-test-assumptions/#:~:text=If%20the%20data%20is%20normally,should%20be%20greater%20than%200.05.&text=From%20the%20output%2C%20the%20two,we%20can%20assume%20the%20normality.
library(tidyverse)
library(ggpubr)
library(rstatix)
library(effsize)
library(dplyr)

path <- file.choose()
path
df <- read.csv(path)
head(df, 3)
df <- df[c("FVC_proj",	"LVC_proj",	"LVC_Nominal_proj")]
head(df, 3)

# ---- adding ID to rows: https://www.geeksforgeeks.org/add-index-id-to-dataframe-in-r/
# number of rows in data frame
num_rows = nrow(df)

# creating ID column vector 
ID <- c(1:num_rows)

# binding id column to the data frame
df <- cbind(ID , df)
head(df, 3)


df.long <- df %>%
  gather(key = "construction", value = "projection", FVC_proj,	LVC_proj,	LVC_Nominal_proj)

df.long %>%
  group_by(construction) %>%
  shapiro_test(projection)

ggqqplot(df.long, "projection", facet.by = "construction")

df.long %>%
  group_by(construction) %>%
  identify_outliers(projection)

model <- aov(projection ~ construction, data = df.long)
plot(model, 1)

anova <- df.long %>% anova_test(projection ~construction)
anova

tukey_hsd(df.long,projection ~construction)

pairwise.t.test(df.long$projection, df.long$construction, p.adjust.method = "bonferroni")
pairwise.t.test(df.long$projection, df.long$construction, p.adjust.method = "BH")

# https://rpkgs.datanovia.com/ggpubr/reference/ggboxplot.html
ggboxplot(df.long, x="construction", y="projection", add="jitter",title="Semantic projection onto the duration scale") + coord_flip() + scale_x_discrete(position = "top")


