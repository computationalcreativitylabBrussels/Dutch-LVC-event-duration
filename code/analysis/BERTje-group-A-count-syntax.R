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
df <- df[c("FVC_proj","LVC_proj","LVC_Nominal_diminutive_proj","LVC_Nominal_diminutive_VL_proj","LVC_Nominal_proj","LVC_diminutive_proj")]
head(df, 3)

df <- rename(df,
             FVC = FVC_proj,
             LVC = LVC_proj,
             LVC_nom_dim = LVC_Nominal_diminutive_proj,
             LVC_nom_dim_VL = LVC_Nominal_diminutive_VL_proj,
             LVC_nom = LVC_Nominal_proj,
             LVC_dim = LVC_diminutive_proj
             )
head(df, 3)

# ---- adding ID to rows: https://www.geeksforgeeks.org/add-index-id-to-dataframe-in-r/
# number of rows in data frame
num_rows = nrow(df)

# creating ID column vector 
ID <- c(1:num_rows)

# binding id column to the data frame
df <- cbind(ID , df)
head(df, 3)

# Transform into long data: 
# gather the before and after values in the same column
df.long <- df %>%
  gather(key = "construction", value = "projection", "FVC","LVC","LVC_nom_dim","LVC_nom_dim_VL","LVC_nom","LVC_dim")
# adding ID to rows: https://www.geeksforgeeks.org/add-index-id-to-dataframe-in-r/ ----

ggboxplot(df.long,x="construction",y="projection", title="Semantic projection onto the duration scale") +  coord_flip() + scale_x_discrete(position = "top")

df.long %>%
  group_by(construction) %>%
  identify_outliers(projection)

ggqqplot(df, "FVC")
ggqqplot(df, "LVC")
ggqqplot(df, "LVC_nom_dim")
ggqqplot(df, "LVC_nom_dim_VL")
ggqqplot(df, "LVC_nom")
ggqqplot(df, "LVC_dim")

df.long %>%
  group_by(construction) %>%
  shapiro_test(projection)

# https://www.datanovia.com/learn/biostatistics/anova/anova-in-r#normality-of-residuals-shapiro-wilk-q-q-plot
ggqqplot(residuals(lm(projection ~ construction, data=df.long)))

ggqqplot(df.long, "projection", facet.by = "construction", size= 0.5)

summary(df)

res.fried <- df.long %>% friedman_test(projection ~ construction | ID)
res.fried
df.long %>% friedman_effsize(projection ~ construction | ID)

df.long %>%
  wilcox_test(projection ~ construction, paired = TRUE, p.adjust.method = "bonferroni")

df.long %>%
  wilcox_test(projection ~ construction, paired = TRUE, p.adjust.method = "BH")

# https://rpkgs.datanovia.com/ggpubr/reference/ggboxplot.html
ggboxplot(df.long, x="construction", y="projection", add="jitter",title="Semantic projection onto the duration scale")

ggpaired(df.long,  x="construction", y="projection", color="construction", palette="jco",title="Semantic projection onto the duration scale")


