library(fastDummies)
library(caret)
library(dplyr)
library(glmnet)
library(car)

set.seed(412)

# Step 1: Convert character categorical variables to factors (for dummy_cols)
cat_vars <- c("workclass", "marital.status", "occupation",
              "relationship", "race", "gender", "native.country")

data_balanced[cat_vars] <- lapply(data_balanced[cat_vars], factor)

# Step 2: One-hot encode categorical variables (remove first dummy to avoid multicollinearity)
data_encoded <- fastDummies::dummy_cols(
  data_balanced,
  select_columns = cat_vars,
  remove_first_dummy = TRUE,
  remove_selected_columns = TRUE
)

# Step 3: Use the existing binary target 'target' (0/1)
# Confirm target exists and is numeric
table(data_encoded$target)

# Step 4: Stratified train-test split (80/20) on 'target'
train_index <- createDataPartition(data_encoded$target, p = 0.8, list = FALSE)
train_data <- data_encoded[train_index, ]
test_data  <- data_encoded[-train_index, ]

# Step 5: Drop original income column (optional)
train_data$income <- NULL
test_data$income <- NULL

# Step 6: Check structure and target distribution in training
str(train_data)
table(train_data$target)

# Step 7: Fit simple numeric glm
model_simple <- glm(target ~ age + hours.per.week + capital.gain + capital.loss,
                    data = train_data,
                    family = binomial)
summary(model_simple)

# Step 8: Check assumptions - multicollinearity and influential points
vif(model_simple)
cooksd <- cooks.distance(model_simple)
sum(cooksd > 4 / nrow(train_data))  # influential points count

# Step 9: Prepare matrices for glmnet
x_train <- model.matrix(target ~ . - 1, data = train_data)  # exclude intercept
y_train <- train_data$target

# Step 10: Run cross-validated glmnet LASSO
cvfit <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 1)
plot(cvfit)

best_lambda <- cvfit$lambda.min
model_glmnet <- glmnet(x_train, y_train, family = "binomial", alpha = 1, lambda = best_lambda)

# Step 11: Fit full glm on train_data (all variables)
model_full <- glm(target ~ ., data = train_data, family = binomial)
summary(model_full)

# Step 12: Use stepwise to reduce model complexity
model_reduced <- step(model_full, direction = "backward")
summary(model_reduced)

# Step 13: Predict on test data using reduced model
probs <- predict(model_reduced, newdata = test_data, type = "response")
preds <- ifelse(probs > 0.5, 1, 0)

# Step 14: Confusion matrix & accuracy
conf_mat <- table(Predicted = preds, Actual = test_data$target)
print(conf_mat)

accuracy <- mean(preds == test_data$target)
cat("Accuracy:", round(accuracy, 4), "\n")


