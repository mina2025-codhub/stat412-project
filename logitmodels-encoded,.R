# Step 1: Set seed for reproducibility
set.seed(412)

# Step 2: One-hot encode categorical variables (except target)
library(fastDummies)
library(caret)
library(dplyr)

data_encoded <- data_complete %>%
  fastDummies::dummy_cols(select_columns = c("workclass", "marital.status", "occupation",
                                             "relationship", "race", "gender", "native.country"),
                          remove_first_dummy = TRUE,
                          remove_selected_columns = TRUE)

# Step 3: Create binary target variable: y = 1 if income >50K
data_encoded$y <- ifelse(data_complete$income == ">50K", 1, 0)

# Step 4: Stratified train-test split (80/20)
train_index <- createDataPartition(data_encoded$y, p = 0.8, list = FALSE)
train_data <- data_encoded[train_index, ]
test_data  <- data_encoded[-train_index, ]

# Step 5: Drop original income column (optional)
train_data$income <- NULL
test_data$income <- NULL

# Step 6: Final check
str(train_data)
table(train_data$y)

# ✅ Use the correct outcome variable: 'y', not 'target'

# Step 7: Simple numeric model
model_simple <- glm(y ~ age + hours.per.week + capital.gain + capital.loss,
                    data = train_data,
                    family = binomial)
summary(model_simple)

# Step 8: Assumption checks
library(car)
vif(model_simple)   # Check multicollinearity

cooksd <- cooks.distance(model_simple)
sum(cooksd > 4 / nrow(train_data))  # Number of influential points


library(glmnet)

# Prepare matrix
x_train <- model.matrix(y ~ . - 1, data = train_data)  # -1 to remove intercept, glmnet adds it
y_train <- train_data$y

cvfit <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 1)  # LASSO (alpha=1)
plot(cvfit)

best_lambda <- cvfit$lambda.min
model_glmnet <- glmnet(x_train, y_train, family = "binomial", alpha = 1, lambda = best_lambda)


# Step 9: Full model (with encoded dummy columns)
model_full <- glm(y ~ ., data = train_data, family = binomial)
summary(model_full)

# Step 10: Reduced model (based on significant variables only)
# You can specify a manual formula or use stepwise selection
model_reduced <- step(model_full, direction = "backward")
summary(model_reduced)

# Step 11: Predict and evaluate
probs <- predict(model_reduced, newdata = test_data, type = "response")
preds <- ifelse(probs > 0.5, 1, 0)

# Confusion matrix
conf_mat <- table(Predicted = preds, Actual = test_data$y)
print(conf_mat)

# Optional: accuracy
accuracy <- mean(preds == test_data$y)
cat("Accuracy:", round(accuracy, 4), "\n")
