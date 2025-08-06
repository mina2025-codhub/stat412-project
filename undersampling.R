library(dplyr)
library(caret)

# Step 1: Load the dataset
file_path <- "C:/Users/USER/Desktop/data_complete.csv"
data_complete <- read.csv(file_path)

# Replace 'target' with your actual target variable name
target_var <- "target"

# Step 2: Check original class distribution
table(data_complete[[target_var]])

# Step 3: Separate majority and minority classes
majority_class <- data_complete %>% filter(!!sym(target_var) == 0)
minority_class <- data_complete %>% filter(!!sym(target_var) == 1)

# Step 4: Undersample majority class
set.seed(412)
majority_undersampled <- majority_class %>% 
  sample_n(size = nrow(minority_class), replace = FALSE)

# Step 5: Combine minority class with undersampled majority class and shuffle
data_balanced <- bind_rows(majority_undersampled, minority_class) %>% 
  sample_frac(1) %>% 
  mutate(row_id = row_number()) %>% 
  select(-row_id)

# Check class distribution after undersampling
table(data_balanced[[target_var]])

# Step 6: Stratified k-fold cross-validation with balanced data
folds <- createFolds(data_balanced[[target_var]], k = 5, list = TRUE, returnTrain = TRUE)

for(i in seq_along(folds)) {
  train_indices <- folds[[i]]
  train_data <- data_balanced[train_indices, ]
  test_data <- data_balanced[-train_indices, ]
  
  cat(sprintf("Fold %d:\n", i))
  cat("Train class distribution:\n")
  print(table(train_data[[target_var]]))
  cat("Test class distribution:\n")
  print(table(test_data[[target_var]]))
  cat("\n")
}

# Define the full file path on your desktop where you want to save the file
# Replace "C:/Users/USER/Desktop/data_complete.csv" with your desired path
file_path <- "C:/Users/USER/Desktop/data_balanced.csv"

# Save the dataset to a CSV file at the specified path
# Use row.names = FALSE to exclude row names from the CSV
write.csv(data_balanced, file = file_path, row.names = FALSE)

str(data_balanced)
