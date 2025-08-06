model_simple <- glm(target ~ age + hours.per.week + capital.gain + capital.loss,
                    data = train_data,
                    family = binomial)

summary(model_simple)

library(car)
vif(model_simple)   # VIF > 5–10 means multicollinearity

cooksd <- cooks.distance(model_simple)
sum(cooksd > 4 / nrow(train_data))  # number of influential points

model_full <- glm(target ~ age + hours.per.week + capital.gain + capital.loss +
                    workclass + marital.status + occupation + gender + race + native.country,
                  data = train_data,
                  family = binomial)

summary(model_full)

model_reduced <- glm(target ~ age + hours.per.week + capital.gain + capital.loss +
                       workclass + marital.status + occupation + gender + race,
                     data = train_data,
                     family = binomial)

summary(model_reduced)

# Predict probabilities
probs <- predict(model_reduced, newdata = test_data, type = "response")

# Classify at threshold 0.5
preds <- ifelse(probs > 0.5, 1, 0)

# Confusion matrix
table(Predicted = preds, Actual = test_data$target)

# Accuracy
mean(preds == test_data$target)

summary(model_reduced)
AIC(model_reduced)
model_reduced$null.deviance
model_reduced$deviance



library(caret)      # for confusionMatrix
library(pROC)       # for AUC calculation

# Assuming models are already fitted:
# model_full and model_reduced

# Predict probabilities on test data
probs_full <- predict(model_full, newdata = test_data, type = "response")
probs_reduced <- predict(model_reduced, newdata = test_data, type = "response")

# Classify using threshold 0.5
preds_full <- ifelse(probs_full > 0.5, 1, 0)
preds_reduced <- ifelse(probs_reduced > 0.5, 1, 0)

# Convert actual target to factor (required by caret::confusionMatrix)
actual <- factor(test_data$target, levels = c(0,1))
pred_full <- factor(preds_full, levels = c(0,1))
pred_reduced <- factor(preds_reduced, levels = c(0,1))

# Confusion matrix and stats for full model
cm_full <- confusionMatrix(pred_full, actual, positive = "1")
acc_full <- cm_full$overall['Accuracy']
sens_full <- cm_full$byClass['Sensitivity']
spec_full <- cm_full$byClass['Specificity']
prec_full <- cm_full$byClass['Precision']
f1_full <- cm_full$byClass['F1']

# Confusion matrix and stats for reduced model
cm_reduced <- confusionMatrix(pred_reduced, actual, positive = "1")
acc_reduced <- cm_reduced$overall['Accuracy']
sens_reduced <- cm_reduced$byClass['Sensitivity']
spec_reduced <- cm_reduced$byClass['Specificity']
prec_reduced <- cm_reduced$byClass['Precision']
f1_reduced <- cm_reduced$byClass['F1']

# Calculate AUC for both models
roc_full <- roc(actual, probs_full)
auc_full <- auc(roc_full)

roc_reduced <- roc(actual, probs_reduced)
auc_reduced <- auc(roc_reduced)

# Extract AIC and BIC
aic_full <- AIC(model_full)
bic_full <- BIC(model_full)

aic_reduced <- AIC(model_reduced)
bic_reduced <- BIC(model_reduced)

# Print comparison summary
comparison <- data.frame(
  Model = c("Full", "Reduced"),
  Accuracy = c(acc_full, acc_reduced),
  Sensitivity = c(sens_full, sens_reduced),
  Specificity = c(spec_full, spec_reduced),
  Precision = c(prec_full, prec_reduced),
  F1_Score = c(f1_full, f1_reduced),
  AUC = c(auc_full, auc_reduced),
  AIC = c(aic_full, aic_reduced),
  BIC = c(bic_full, bic_reduced)
)

print(comparison)

