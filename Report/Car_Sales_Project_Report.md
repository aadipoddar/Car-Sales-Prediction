# A PROJECT REPORT

## On

# AN AUDIT-FIRST COMPARATIVE EVALUATION OF TEN MACHINE LEARNING MODELS FOR VEHICLE CONFIGURATION DEMAND FORECASTING ON 12.1 MILLION SALES RECORDS

## Submitted to
### KIIT Deemed to be University

### In Partial Fulfilment of the Requirement for the Award of
## BACHELOR'S DEGREE IN COMPUTER SCIENCE AND ENGINEERING

**BY**

Prerona Karmakar — 23051689

Aadi Poddar — 23051641

**Under the guidance of**

Dr. Mahendra Kumar Gourisaria

Associate Professor

---

### SCHOOL OF COMPUTER ENGINEERING
### KALINGA INSTITUTE OF INDUSTRIAL TECHNOLOGY
### BHUBANESWAR, ODISHA - 751024

**Session: 2026-2027**

---

\newpage

### KIIT Deemed to be University
### School of Computer Engineering
### Bhubaneswar, Odisha - 751024

## CERTIFICATE

This is to certify that the report entitled **"AN AUDIT-FIRST COMPARATIVE EVALUATION OF TEN MACHINE LEARNING MODELS FOR VEHICLE CONFIGURATION DEMAND FORECASTING ON 12.1 MILLION SALES RECORDS"**

Submitted by:

- Prerona Karmakar — 23051689
- Aadi Poddar — 23051641

is a record of bonafide work carried out by them, in the partial fulfilment of the requirement for the award of Degree of Bachelor of Computer Science & Engineering at KIIT Deemed to be University, Bhubaneswar. This work is done during the year 2026-2027, under our guidance.

Date: ____ / ____ / ________

---

Dr. Mahendra Kumar Gourisaria

Associate Professor

Project Guide

---

\newpage

## DECLARATION

We do hereby declare that this report entitled **"AN AUDIT-FIRST COMPARATIVE EVALUATION OF TEN MACHINE LEARNING MODELS FOR VEHICLE CONFIGURATION DEMAND FORECASTING ON 12.1 MILLION SALES RECORDS"**, submitted by Prerona Karmakar (23051689) and Aadi Poddar (23051641), in partial fulfilment of the requirement for the award of the degree of Bachelor of Technology in Computer Science and Engineering at the School of Computer Engineering, Kalinga Institute of Industrial Technology (KIIT), Deemed to be University, Bhubaneswar, is our own work and has not been submitted to any other institute.

All the data, results and figures reported here were produced by us during the project period. Any material taken from published work has been cited in the bibliography.

Prerona Karmakar — Roll No.: 23051689

Aadi Poddar — Roll No.: 23051641

Place: Bhubaneswar

Date: ____ / ____ / ________

---

\newpage

## ACKNOWLEDGEMENTS

We wish to extend our heartfelt thanks to our supervisor, Dr. Mahendra Kumar Gourisaria, whose guidance, expertise and steady support were instrumental in the successful completion of this project. His insistence that we justify every number rather than simply report it is the reason this project became an audit before it became a benchmark.

We are also grateful to the School of Computer Engineering for providing the computing facilities and the academic environment in which this study was carried out. The source file for this project is 570 megabytes and holds over twelve million rows, and processing it on ordinary laptop hardware was only possible because we were encouraged to design a pipeline that a normal machine could finish.

We extend our appreciation to our founder, Dr. Achyuta Samanta, for furnishing the essential resources and facilities that allowed us to carry out this research work.

We also thank each other. Several times during this project a promising result turned out to be an artefact, and each time the person who found it told the other rather than letting it stand. Three of the four obvious ways to approach this dataset were rejected that way, and the report is honest because of it.

Finally, we appreciate the understanding, patience and encouragement of our families and friends throughout this work.

Sincerely,

Prerona Karmakar — 23051689

Aadi Poddar — 23051641

---

\newpage

## ABSTRACT

Car makers decide how many vehicles to build months before anyone buys them, and those decisions are made for each version of each car rather than for the brand as a whole. A forecast that works at the level of a single build configuration is therefore worth real money, and that is the level at which this project works.

This project benchmarks ten machine learning models and a stacking fusion on a public collection of 12,132,666 Mercedes-Benz sales records covering 2020 to 2025, distributed as a single 570.3 megabyte file with nine columns. The unusual part of the work is that no modelling code was written until the file had been audited in full, and the audit changed the entire study.

The audit found that two of the nine columns carry no information at all. `Region` holds the single value "Global" on every row and `Sales Volume` holds the value 1 on every row, so one row is one car. It then found that all three of the obvious prediction targets are degenerate. Sales volume cannot be regressed because its variance is zero. Base price can be predicted to an R² of 0.7705, but the car model name alone explains 0.7648 of price variance, so a gradient booster with access to every column recovers a seventeen-entry lookup table and adds 0.0057. Fuel type has no conditional signal anywhere: measured inside each year separately on unit-weighted tables across all 12.1 million rows, its association with model, colour and turbo never exceeds a Cramér's V of 0.0018. A fourth finding explains why the file looks richer than it is. Horsepower and price correlate at 0.4425 across all rows but at 0.0001 inside each car model, with a per-model mean of −0.0027. The pooled figure is produced entirely by three price bands, which is Simpson's paradox in textbook form.

Aggregating the rows by model, year, colour, fuel type and turbo produces 7,686 configuration cells whose unit counts run from 1 to 48,862, and demand exists at this level even though it does not exist at the row level. The splitting decision then mattered more than any model choice. A random split of those cells scores 0.9884 and a group holdout 0.9859, and both are meaningless, because every configuration recurs in nearly every year and the model is being asked to recall a level rather than forecast one. Training on 2021 to 2024 and testing on 2025 is the only protocol that asks a genuine question, and it is the one reported. A sampling-precision leak was also found and removed, in which each cell's mean price and mean horsepower encode the cell's own size through a σ over root n signature, measured at a correlation of −0.4825 for horsepower against a theoretical −0.5.

On the corrected features and the honest protocol, CatBoost leads at R² 0.984 with a mean absolute error of 150 vehicles per configuration, the stacking fusion reaches 0.970 and LightGBM 0.956. Every fitted entry clears naive persistence at 0.8668, but unevenly: the best cuts the average error from 434 vehicles to 150 while k-nearest neighbours adds 0.011 in R² and no improvement at all in mean absolute error. Rescaling persistence by the four true per-fuel growth factors reaches 0.9957, which locates the whole benchmark: the task is very nearly the problem of estimating four numbers, and the winning model captured 90.9 percent of the headroom that was ever available.

**Keywords:** Demand Forecasting, Data Audit, Data Leakage, Temporal Validation, Benchmark Validity, Simpson's Paradox, Gradient Boosting, CatBoost, FT-Transformer, Stacking Fusion, Naive Persistence, Tabular Machine Learning

---

\newpage

## TABLE OF CONTENTS

| Sl. No | Topic | Page |
|-------|-------|------|
| | Certificate | |
| | Declaration | |
| | Acknowledgements | |
| | Abstract | |
| | List of Figures | |
| | List of Tables | |
| | List of Abbreviations | |
| **1** | **Chapter 1: Introduction** | |
| | 1.1 Machine Learning | |
| | 1.2 Regression and Forecasting | |
| | 1.3 Demand Forecasting in the Automotive Industry | |
| | 1.4 Why This Problem Is Harder Than It Looks | |
| | 1.5 Problem Statement | |
| | 1.6 Objectives of the Project | |
| | 1.7 Scope of the Project | |
| | 1.8 Organisation of the Report | |
| **2** | **Chapter 2: Basic Concepts** | |
| | 2.1 The Study of Machine Learning | |
| | 2.1.1 Supervised Learning | |
| | 2.1.2 Unsupervised Learning | |
| | 2.1.3 Reinforcement Learning | |
| | 2.1.4 Regression | |
| | 2.1.5 Classification | |
| | 2.2 Theory | |
| | 2.2.1 From a Transaction Log to a Forecasting Table | |
| | 2.2.2 Skewed Targets and the Log Transform | |
| | 2.2.3 Encoding Categorical Attributes | |
| | 2.2.4 Lag Features and a Cell's Own History | |
| | 2.2.5 Linear Models and Ridge Regularisation | |
| | 2.2.6 Instance-Based Learning | |
| | 2.2.7 Kernel Methods and Support Vector Regression | |
| | 2.2.8 Decision Trees | |
| | 2.2.9 Bagging and Random Forests | |
| | 2.2.10 Gradient Boosting | |
| | 2.2.11 Attention-Based Models for Tabular Data | |
| | 2.2.12 Stacking and Non-Negative Least Squares | |
| | 2.2.13 Confounding and Simpson's Paradox | |
| | 2.2.14 Measuring Association: Eta Squared and Cramér's V | |
| | 2.2.15 Data Leakage | |
| | 2.2.16 Temporal Validation | |
| | 2.2.17 Baselines in Forecasting | |
| | 2.2.18 Hyperparameter Optimisation | |
| | 2.2.19 Statistical Testing Between Models | |
| **3** | **Chapter 3: Literature Review** | |
| | 3.1 Demand Forecasting in the Automotive Industry | |
| | 3.2 Recent Studies on Vehicle Price and Sales Prediction | |
| | 3.3 Gradient Boosting on Tabular Data | |
| | 3.4 Deep Learning for Tabular Data | |
| | 3.5 Data Leakage and Benchmark Validity | |
| | 3.6 Forecast Evaluation and the Role of Baselines | |
| | 3.7 Summary Table of Reviewed Literature | |
| | 3.8 Research Gap Addressed by This Work | |
| **4** | **Chapter 4: Project Analysis** | |
| | 4.1 Analysis of the Problem | |
| | 4.2 Why This Dataset Was Chosen | |
| | 4.3 Requirement Analysis | |
| | 4.4 Hardware and Software Used | |
| | 4.5 Feasibility Study | |
| | 4.6 System Workflow | |
| | 4.7 Design Decisions and Their Justification | |
| **5** | **Chapter 5: Implementation** | |
| | 5.1 Dataset Used | |
| | 5.2 Exploratory Data Analysis | |
| | 5.3 The Structural Audit and the Rejected Framings | |
| | 5.4 The Fuel Transition: What There Is To Learn | |
| | 5.5 Aggregation and Target Construction | |
| | 5.6 Data Splitting | |
| | 5.7 Feature Engineering | |
| | 5.8 The Sampling-Precision Leakage Audit | |
| | 5.9 The Ten Models | |
| | 5.10 The Stacking Fusion | |
| | 5.11 Hyperparameter Tuning with Optuna | |
| | 5.12 Evaluation Metrics | |
| | 5.13 Training-Free Baselines | |
| | 5.14 Software Structure of the Project | |
| **6** | **Chapter 6: Results and Discussion** | |
| | 6.1 The Baselines | |
| | 6.2 Main Model Comparison | |
| | 6.3 Where R² and Mean Absolute Error Disagree | |
| | 6.4 How Much Signal the Task Contains | |
| | 6.5 The Six Metrics Rank the Table Differently | |
| | 6.6 Computational Cost | |
| | 6.7 Why the Stacking Fusion Did Not Win | |
| | 6.8 The Split Protocol as a Result | |
| | 6.9 Discussion | |
| | 6.10 Limitations | |
| **7** | **Chapter 7: Conclusion and Future Work** | |
| | 7.1 Conclusion | |
| | 7.2 Future Work | |
| **8** | **Chapter 8: Bibliography** | |
| **9** | **Chapter 9: Individual Contribution** | |

---

\newpage

## LIST OF FIGURES

| Sl. No | Title | Section |
|-------|-------|---------|
| 1 | Machine Learning Life Cycle | 1.1 |
| 2 | Types of Machine Learning | 2.1 |
| 3 | Regression and Classification Compared | 2.1.5 |
| 4 | Applications of Demand Forecasting in Manufacturing | 1.3 |
| 5 | Aggregating a Transaction Log into Configuration Cells | 2.2.1 |
| 6 | Categorical Encoding Schemes Compared | 2.2.3 |
| 7 | Building Lag Features from a Configuration's History | 2.2.4 |
| 8 | Bagging Against Boosting | 2.2.10 |
| 9 | Random Split Against Temporal Split | 2.2.16 |
| 10 | Complete Project Workflow | 4.6 |
| 11 | Marginal Distributions of Every Categorical Column | 5.2.1 |
| 12 | Total Units Sold Per Year | 5.2.2 |
| 13 | Base Price by Car Model | 5.2.4 |
| 14 | Horsepower Against Price, Coloured by Car Model | 5.2.5 |
| 15 | Correlation Matrix Pooled and Within Price Tier | 5.2.6 |
| 16 | Cramér's V Between Fuel Type and Each Other Attribute | 5.3.4 |
| 17 | The Fuel Transition Across Six Years | 5.4 |
| 18 | Distribution of Units per Configuration Cell | 5.5 |
| 19 | Split Protocols and Training-Free Baselines | 5.6 |
| 20 | The Sampling-Precision Leakage Signature | 5.8 |
| 21 | Regression Leaderboard on the Held-Out Year | 6.2 |
| 22 | What the Task Contains, in Four References | 6.4 |
| 23 | Fit Time Against Test-Year R² | 6.6 |
| 24 | Rank of Each Entry Under Each of the Six Metrics | 6.5 |

---

## LIST OF TABLES

| Sl. No | Title | Section |
|-------|-------|---------|
| I | Dataset Columns and Their Role in the Study | 5.1 |
| II | Dataset Inventory Measured From the Source File | 5.1 |
| III | Marginal Distribution of the Seventeen Car Models | 5.2.1 |
| IV | Marginal Distribution of Fuel Type and Turbo | 5.2.1 |
| V | Rows and Units by Year | 5.2.2 |
| VI | Price Bands and Their Member Models | 5.2.4 |
| VII | Horsepower-Price Correlation Within Each Car Model | 5.2.5 |
| VIII | Variance Explained by Car Model Name | 5.2.5 |
| IX | Correlation Matrix Pooled Across All Rows | 5.2.6 |
| X | Correlation Matrix Computed Within Price Tier | 5.2.6 |
| XI | Association Between Configuration Attributes | 5.3.4 |
| XII | The Three Obvious Framings, All Tested and All Rejected | 5.3.5 |
| XIII | Fuel Mix by Year as a Percentage of Units Sold | 5.4 |
| XIV | Largest Share Swing by Attribute Across Six Years | 5.4 |
| XV | Persistence Performance Broken Out by Fuel Type | 5.4 |
| XVI | The Four Per-Fuel Growth Factors for 2025 | 5.4 |
| XVII | Target Distribution Across the 7,686 Configuration Cells | 5.5 |
| XVIII | Demand Tier Counts | 5.5 |
| XIX | The Four Split Protocols Compared Under One Fixed Model | 5.6 |
| XX | The Frozen Temporal Partition | 5.6 |
| XXI | The Sixteen Features | 5.7 |
| XXII | Training-Set Medians Used for Imputation | 5.7 |
| XXIII | Leakage Signature Measured Against Theory | 5.8 |
| XXIV | Effect of the Leak Under a Fixed Reference Model | 5.8 |
| XXV | The Ten Models, Their Families and Encodings | 5.9 |
| XXVI | Hardware and Software Environment | 4.4 |
| XXVII | Optuna Search Spaces and Trial Budgets | 5.11 |
| XXVIII | Hyperparameters Selected on the 2024 Validation Year | 5.11 |
| XXIX | Tuning Cost by Model | 5.11 |
| XXX | Training-Free Baselines on the Temporal Protocol | 6.1 |
| XXXI | Regression Results on the Held-Out Test Year 2025 | 6.2 |
| XXXII | Gain Over Persistence in R² and in Vehicles | 6.3 |
| XXXIII | Headroom Decomposition in Four References | 6.4 |
| XXXIV | Rank of Each Entry Under Each of the Six Metrics | 6.5 |
| XXXV | Fit Time Against Test-Year Accuracy | 6.6 |
| XXXVI | Deployment Recommendation by Scenario | 6.9 |
| XXXVII | Objectives Set Against Outcomes Achieved | 7.1 |

---

## LIST OF ABBREVIATIONS

| Abbreviation | Full Form |
|---|---|
| AMG | Aufrecht Melcher Grossaspach (Mercedes performance division) |
| ANN | Artificial Neural Network |
| ARIMA | Autoregressive Integrated Moving Average |
| CART | Classification and Regression Tree |
| CLS | Classification Token |
| CPU | Central Processing Unit |
| CSV | Comma Separated Values |
| EDA | Exploratory Data Analysis |
| FT | Feature Tokenizer |
| GELU | Gaussian Error Linear Unit |
| GPU | Graphics Processing Unit |
| k-NN | k-Nearest Neighbours |
| MAE | Mean Absolute Error |
| MedAE | Median Absolute Error |
| ML | Machine Learning |
| MSE | Mean Squared Error |
| NNLS | Non-Negative Least Squares |
| RAM | Random Access Memory |
| RBF | Radial Basis Function |
| RMSE | Root Mean Squared Error |
| RNN | Recurrent Neural Network |
| R² | Coefficient of Determination |
| sMAPE | Symmetric Mean Absolute Percentage Error |
| SVM | Support Vector Machine |
| SVR | Support Vector Regression |
| TPE | Tree-structured Parzen Estimator |

---

\newpage
# Chapter 1
# Introduction

## 1.1 Machine Learning

Machine learning is the branch of artificial intelligence where a computer learns a rule from examples instead of being given the rule directly. We collect a large number of past cases, show them to the computer, and let it work out the pattern that connects the inputs to the answer. The approach has spread into almost every industry over the past two decades, and manufacturing is one of the places where it has the clearest financial value, because a factory that plans the right quantity saves money twice over.

The machine learning life cycle starts with data collection. In this project the collection stage was already complete before we began, because the car industry has recorded its sales in fine detail for decades. The file used here holds 12,132,666 individual vehicle sales, one row per car, spanning six years. That is a large amount of raw material, and it is easy to assume that a file of that size must be informative. One of the main findings of this project is that size and information are not the same thing.

The second stage is data preparation, and this is where the present project spent most of its effort. Preparation normally means handling missing values and fixing formats. Here it meant something more fundamental: checking whether the file supports a prediction problem at all. It does not, in its raw form. Two of the nine columns are constant, and all three of the prediction targets a reader would naturally reach for turn out to be degenerate for three different reasons. The preparation stage therefore had to construct a new target by aggregation before any model could be trained.

The third stage is model selection. The choice depends on the shape of the problem. Here the answer is a count of vehicles, which is a number rather than a label, so the task is regression rather than classification. Within regression the candidates range from a penalised linear fit through kernel methods, tree ensembles and gradient boosting to attention-based neural networks, and this project benchmarks one representative of each family so that the comparison covers the space rather than a favourite corner of it.

Training fits the chosen model to the prepared data. Tuning then adjusts the settings the model does not learn for itself, such as how deep a tree may grow or how strongly to penalise large coefficients. In this project Optuna searched 346 configurations across the ten models, using a validation year that the final test year never touched.

The final stage is testing on data the model has never seen. This is the only number that carries information, and on a forecasting problem the definition of unseen is stricter than usual. It is not enough that the test rows were held out. They have to be held out in a way that respects time, because a model that has seen the future during training is not forecasting anything. Section 5.6 shows that on this dataset the choice of holdout rule moves the reported R² by 0.2795, which is nearly three times the entire spread between the best and worst of our ten tuned models.

*[Figure 1: Machine Learning Life Cycle]*

---

## 1.2 Regression and Forecasting

Supervised learning splits into two families depending on what the answer looks like. If the answer is one of a fixed set of labels, the task is classification. If the answer is a number on a continuous scale, the task is regression. This project is a regression project: the quantity being predicted is how many vehicles of a particular configuration will be sold in a given year, and that is a count that can take any value from one to tens of thousands.

Forecasting is regression with an extra constraint attached. In an ordinary regression problem the rows are interchangeable, so any random selection of them can serve as a test set. In a forecasting problem the rows carry a time stamp, and the only honest test is one where the model is asked about a period later than everything it was trained on. Break that rule and the reported score stops measuring forecasting ability and starts measuring memory.

The distinction sounds academic until it is measured. On this dataset a single fixed gradient booster scores 0.9884 under a random split, 0.9859 when whole unseen configurations are held out, and 0.7089 when it is trained on years up to 2024 and asked about 2025. Nothing changed except the rule for deciding which rows go where. A study on this file could have reported almost any headline it wanted by choosing a protocol, and a reader looking only at the final table would not have been able to tell.

Regression is scored differently from classification. There is no accuracy, no confusion matrix and no notion of a class being caught or missed. Instead the metrics measure how far the predictions land from the truth. The coefficient of determination, written R², reports what share of the variation in the target the model explained, with zero meaning it did no better than predicting the average everywhere and one meaning it was perfect. Mean absolute error averages the size of the mistakes in the original units, which here is vehicles. Root mean squared error squares the mistakes before averaging, so large misses count for much more than small ones. This project reports six such measures rather than one, and Section 6.5 shows that they rank the models differently, which is itself one of the findings.

---

## 1.3 Demand Forecasting in the Automotive Industry

The car industry is one of the largest manufacturing sectors in the world, and the number of vehicles it sells is watched far beyond the companies themselves. Tens of millions of new cars are sold every year, and each one is the end point of a long chain that runs from steel and semiconductors through assembly plants, transport ships and dealer lots. A single sale therefore stands for a great deal of committed work and money. Governments read national car sales as a sign of household confidence, suppliers read them as a signal of orders to come, and manufacturers read them as the score by which a model year is judged.

What makes the count hard to plan for is that a modern car is not one product but many. A single nameplate is offered in several colours, more than one engine and a list of options, so one model can leave the factory in hundreds of distinct forms. Each of those forms has its own parts list, its own supplier orders and its own build slot. A plant does not need a number for the brand. It needs a number for each build combination: how many black diesel C-Class with a turbo, how many white electric GLC without one.

Meanwhile the lead time between deciding to build a car and selling it is measured in months rather than days. Demand can move inside that window for reasons no dealer controls, such as fuel prices, interest rates, a change in tax rules or a shortage of one component. Get the number too high and unsold cars sit on lots, tying up money and eventually being discounted. Get it too low and buyers walk to another showroom and may not come back. A forecast that works at the configuration level is therefore worth real money, and it is the level at which this project works.

The largest change now running through the sector is the move away from petrol and diesel towards hybrid and electric power. This shift does not affect every part of the market evenly. Body styles, colour preferences and trim choices tend to drift slowly, while the share of each fuel type can move by several percentage points in a single year. A forecasting method that assumes next year looks like last year will therefore hold up well on the stable attributes and fail on the one that is actually moving. Section 5.4 shows that this is exactly what happens on our data, and it turns out to be the single most useful fact in the whole project for interpreting the results.

*[Figure 4: Applications of Demand Forecasting in Manufacturing]*

---

## 1.4 Why This Problem Is Harder Than It Looks

Machine learning projects on sales data usually follow one recipe. Take a public table, pick a column to predict, split the rows at random, train eight or ten models, and report the one with the highest score. The recipe is easy to follow and it almost always produces a large number.

What the recipe does not do is check two things. It does not check whether the column being predicted can be predicted at all, and it does not check whether the split being used asks the model a real question. When those checks are skipped, a high score can mean the model is good or it can mean the task was empty, and the reader has no way to tell which.

This project puts the checks first, and on this dataset they changed everything.

**The obvious targets are all degenerate.** `Sales Volume` is constant at 1 on every one of the 12.1 million rows, so it has zero variance and cannot be regressed. `Base Price` can be predicted to an R² of 0.7705, which looks respectable until you measure that the car model name alone explains 0.7648 of price variance, at which point it becomes clear that a gradient booster with access to every other column has recovered a seventeen-entry lookup table and added 0.0057. `Fuel Type` has no conditional signal at all: measured inside each year separately on unit-weighted tables covering every row, its association with model, colour and turbo never rises above a Cramér's V of 0.0018.

**A relationship that looks real is an artefact.** Across all rows, horsepower and price correlate at 0.4425, which invites the reading that powerful cars cost more. Inside each of the seventeen car models that same correlation is essentially zero, with a per-model mean of −0.0027 and a largest magnitude anywhere of 0.0187. The pooled figure is produced entirely by three price bands, since the expensive models also happen to be the powerful ones. Any study reporting the pooled 0.4425 as a finding would be reporting the tier structure rather than an engineering relationship.

**The split decides the headline.** Once a well-posed target is constructed by aggregation, the choice of holdout rule moves the score from 0.9884 to 0.7089 with nothing else changed. The two high figures are worthless because each configuration recurs in nearly every year, so a random split shows the model a configuration's sales level during training and then asks it to recall that level.

**A feature the analyst built himself leaks the answer.** Aggregation gives each cell the mean price and mean horsepower of the cars inside it. Because price is drawn from a fixed band, a cell holding n cars has a mean whose distance from the band centre shrinks as n grows, so that distance quietly encodes the count being predicted.

Each of these four problems produces a plausible-looking number if it is left alone. Finding them was most of the work of this project, and documenting them is treated here as a result rather than as preliminary tidying.

---

## 1.5 Problem Statement

Given a public collection of 12,132,666 vehicle sales records with nine columns per row, establish whether the file supports a well-posed prediction problem at all, construct one if it does not, choose a validation protocol that asks a genuine forecasting question rather than a recall question, remove any feature that encodes the answer, and then benchmark a set of machine learning models against training-free baselines using metrics that expose where they disagree.

The problem has five parts. The first is auditing the raw file to find constant columns, degenerate targets and confounded relationships before any modelling begins. The second is constructing a target that actually varies, which here means aggregating individual sales into configuration cells and forecasting the count in each. The third is choosing a split protocol, which on this data turns out to matter more than the choice of model. The fourth is detecting and repairing leakage introduced by the aggregation itself. The fifth is running a fair benchmark across model families and reporting it against a baseline that costs nothing to compute, so that a reader can tell which models earned their keep.

---

## 1.6 Objectives of the Project

The project set out with eight objectives.

**Objective 1.** To profile all 12,132,666 rows of the source file completely, recording the schema, the distinct value counts, the marginal distributions, the missing cells and any column whose variance is zero.

**Objective 2.** To test each of the three obvious prediction targets against a reference that shows what a trivial method would achieve, and to reject any framing where a model cannot beat that reference by a useful margin.

**Objective 3.** To measure the correlation structure of the file both pooled and within groups, so that confounded relationships are identified as confounding rather than reported as findings.

**Objective 4.** To construct a well-posed forecasting target by aggregation, verifying the aggregation by checking that the cell counts sum exactly back to the original row count.

**Objective 5.** To compare candidate split protocols under one fixed model, so that the effect of the protocol is measured separately from the effect of the model, and to adopt the protocol that asks a genuine forecasting question.

**Objective 6.** To audit the engineered features for leakage, to measure the size of any channel found against its theoretical value, and to repair it with a substitute a real forecaster would actually have available.

**Objective 7.** To benchmark ten models spanning linear, instance-based, kernel, single-tree, bagged, boosted and attention-based families, plus a stacking fusion, all tuned with the same optimiser against the same validation year and each scored exactly once on a frozen test year.

**Objective 8.** To report six complementary error metrics alongside training-free baselines, and to quantify how much signal the task contains so that a reader can judge what a given score actually represents.

---

## 1.7 Scope of the Project

The scope is wide in its model coverage and in its evaluation, and deliberately narrow in three places.

On coverage, ten models are benchmarked and they span the space rather than one corner of it: ridge regression for the linear family, k-nearest neighbours for the instance-based family, support vector regression for the kernel family, a single CART tree for interpretability, random forest and extra trees for bagging, XGBoost, LightGBM and CatBoost for boosting, and an FT-Transformer for the attention-based family. A non-negative least squares stacking fusion is added as an eleventh entry. Every model is tuned rather than run at defaults, and each family receives the encoding it actually needs rather than one compromise matrix imposed on all of them.

On evaluation, six metrics are computed for every entry, two training-free baselines sit in the same table as the models rather than in a footnote, and an oracle decomposition quantifies how much of the available signal each model captured.

The first narrowing is that the dataset is synthetic. Our own audit is the evidence: prices are uniform draws inside model-keyed bands, colour and fuel are independent of every other attribute to within a Cramér's V of 0.001, and only the fuel mix drifts over time. Real vehicle demand has promotions, supply constraints, competitor launches, regional variation and price elasticity, none of which exist in this file. The ranking of the ten models here should therefore not be transferred to a real planning system. What does transfer is the methodology.

The second narrowing is that the test set is a single year of 1,343 cells scored once. That design avoids selecting on the test year, but it means the leaderboard rests on one temporal transition, and the paired significance tests specified in Section 5.12 could not be run on a single transition.

The third narrowing is that `Year` is deliberately excluded from the feature set, because tree models cannot extrapolate beyond the range they were trained on and the test year lies outside that range by construction. No model in this study can therefore express a trend directly, and all of them must infer drift through the lag features instead.

---

## 1.8 Organisation of the Report

The report is arranged in nine chapters.

Chapter 1, the present chapter, introduces machine learning, regression and forecasting, explains why automotive demand forecasting matters and why this particular problem is harder than it appears, and states the problem, objectives and scope.

Chapter 2 covers the concepts needed to follow the rest of the report. It explains the types of machine learning and the difference between regression and classification, then works through the specific theory this project uses: aggregation, log transforms, categorical encoding, lag features, each of the model families, stacking, confounding and Simpson's paradox, association measures, data leakage, temporal validation, forecasting baselines, hyperparameter search and significance testing.

Chapter 3 reviews the published literature on automotive demand forecasting and vehicle price prediction, on gradient boosting and deep learning for tabular data, on leakage and benchmark validity, and on forecast evaluation, and ends by stating the gap this project addresses.

Chapter 4 analyses the project: the problem, the choice of dataset, the requirements, the hardware and software, the feasibility, the workflow and the main design decisions.

Chapter 5 describes the implementation in full, from the raw file through the exploratory analysis, the structural audit, the fuel-transition measurement, the aggregation, the split comparison, the feature construction, the leakage audit, the ten model implementations, the fusion, the tuning procedure, the metrics and the baselines.

Chapter 6 reports and discusses all results, including the baselines, the main comparison, the disagreement between R² and mean absolute error, the headroom decomposition, the metric rank crossings, computational cost, the negative fusion result, the split protocol treated as a result in itself, the discussion and the limitations.

Chapter 7 concludes and lists future work. Chapter 8 is the bibliography. Chapter 9 records the individual contribution of each team member.

---

\newpage
# Chapter 2
# Basic Concepts

The idea of a machine that learns from data goes back to the late nineteen fifties, when Arthur Samuel wrote a checkers program that improved by playing against itself. The field has grown enormously since then, but the central idea has not changed. A computer studies a collection of past cases, finds patterns in them, and uses those patterns to decide about a case it has not seen.

This chapter covers the concepts a reader needs in order to follow the rest of the report. Section 2.1 covers machine learning in general. Section 2.2 covers the specific theory this project uses, in roughly the order it appears in the pipeline. Several of the sections in 2.2 are unusual for a project report of this kind, because this project spends as much effort on auditing the data as on fitting models, and the audit needs its own vocabulary.

---

## 2.1 The Study of Machine Learning

Machine learning is usually divided into three types depending on what feedback the learning algorithm receives.

*[Figure 2: Types of Machine Learning]*

### 2.1.1 Supervised Learning

In supervised learning every training example arrives with the correct answer attached. The algorithm sees an input and the output it should have produced, measures how wrong it was, and adjusts itself. Almost all deployed machine learning is supervised, because having a correct answer makes the problem far easier to solve and far easier to check.

This project is supervised. Each configuration cell carries a count of vehicles actually sold, and that count is the answer the model has to reproduce. The label costs nothing to obtain, because it is simply the number of rows that fell into the cell.

### 2.1.2 Unsupervised Learning

In unsupervised learning there are no correct answers. The algorithm receives a pile of data and is asked to find structure in it. Clustering groups similar items, topic models find themes, and dimensionality reduction finds a smaller set of directions that captures most of the variation.

This project does not use an unsupervised model, but several of the audit measurements in Chapter 5 are unsupervised in spirit. Measuring how much of price variance is explained by the model name, or how strongly two categorical columns are associated, uses no target at all. Those measurements are what establish that three of the four obvious framings are degenerate.

### 2.1.3 Reinforcement Learning

In reinforcement learning an agent takes actions in an environment and receives rewards or penalties, learning a policy that maximises reward over time. There is no correct answer for any single action, only a score that arrives later. This is how programs learn to play games and how robots learn to move. It is not used in this project and is mentioned for completeness.

### 2.1.4 Regression

If the correct answer is a number on a continuous scale, the task is regression. Predicting the price of a house, the temperature tomorrow, or the number of vehicles a configuration will sell are all regression problems, and the last of those is what this project does.

Regression models are scored by how far the predictions land from the truth, and several measures exist because they answer different questions. Mean absolute error averages the size of the mistakes and treats every case equally. Mean squared error averages the squares, which punishes large mistakes far more heavily. Root mean squared error takes the square root of that so the number returns to the original units. Median absolute error takes the middle mistake and ignores the tail entirely. The coefficient of determination, R², reports the share of variance explained, which puts different datasets on a comparable scale.

The relationship between these measures matters here more than usual, because the target in this project spans four orders of magnitude. The smallest configuration cell sold one vehicle and the largest sold 48,862. On a target like that, a metric that weights cases by size and a metric that weights them equally will not agree, and Section 6.5 shows them disagreeing in a way that changes which model a reader would pick.

### 2.1.5 Classification

If the correct answer is one of a fixed set of labels, the task is classification. Deciding whether an email is spam or which of ten digits an image shows are classification problems.

This project contains no classification task, and that absence is a result rather than an oversight. The natural classification framing on this file is to predict a vehicle's fuel type from its other attributes. Section 5.3 shows that fuel type is statistically independent of every other column within any given year, so the best available predictor is the year's own marginal distribution, which is a lookup table rather than a model. Section 5.3.4 reports all eighteen association measurements that close this framing.

*[Figure 3: Regression and Classification Compared]*

---

## 2.2 Theory

### 2.2.1 From a Transaction Log to a Forecasting Table

A transaction log records one event per row. A forecasting table records one time series observation per row. These are different objects, and turning the first into the second is a modelling decision rather than a formatting step.

The file used here is a transaction log: one row per vehicle sold, with the vehicle's attributes and the year. There is nothing to forecast at that level, because every row records something that already happened to exactly one car and the row carries no quantity that varies. The information that a planner needs is not in any single row. It is in how many rows share a particular combination of attributes in a particular year.

Aggregation extracts that. Choosing a set of grouping keys and counting the rows in each group turns twelve million events into a much smaller table of counts, and those counts do vary, do have a history and can be forecast. In this project the keys are car model, year, colour, fuel type and turbo flag, and the result is 7,686 cells built from 1,360 distinct configurations observed across six years.

Two things about aggregation deserve care. The first is verification. It is easy to lose or duplicate rows in a grouping operation, so the aggregation must be checked by confirming that the cell counts sum back exactly to the original row count. The second is that aggregation creates new columns which did not exist before, such as the mean price of the cars inside a cell, and those columns are engineered features with properties nobody chose. Section 2.2.15 explains why one of them had to be removed.

*[Figure 5: Aggregating a Transaction Log into Configuration Cells]*

### 2.2.2 Skewed Targets and the Log Transform

A target is skewed when most of its values are small and a few are very large. The counts in this project are strongly skewed: the median cell sold 296 vehicles, the mean is 1,578.5 because the mean is dragged upward by the tail, and the largest cell sold 48,862. The skewness statistic is 4.886, and the largest ten percent of cells account for 65.35 percent of all units.

Fitting a squared-error loss directly on a target like that is a mistake, because squaring makes the loss almost entirely about the few enormous cells. A model can reduce its total loss more by improving its estimate for one cell selling forty thousand cars than by getting several hundred small cells exactly right, so the optimiser will do the former and ignore the latter.

The standard repair is to fit on the logarithm of the target instead. Using `log1p`, which computes the log of one plus the value, handles cells with a count of zero or one without producing an infinite value. In log space the distance between 100 and 200 is the same as the distance between 10,000 and 20,000, so a proportional error counts the same wherever it occurs, which is what a planner actually cares about. Predictions are then inverted with `expm1` and clipped at zero before any metric is computed, so every reported error remains in real vehicles.

The transform has one consequence worth stating. Because the loss is minimised in log space but the metrics are reported in real units, a model can succeed on its own terms and still look mediocre on a size-weighted metric. This project reports R² in log space alongside R² in real units precisely so that the gap between the two is visible, and Section 6.5 shows one model, the single decision tree, where the two disagree sharply.

### 2.2.3 Encoding Categorical Attributes

Four of the features in this project are categorical: the car model with seventeen values, the colour with ten, the fuel type with four and the turbo flag with two. Every model needs those turned into numbers, and there are three main ways to do it.

**One-hot encoding** creates a separate binary column for each level. A colour column with ten values becomes ten columns, exactly one of which is a one for any given row. This is the safe default because it invents no ordering. Its cost is width: the four attributes here expand into thirty-three binary columns, which dilutes the eight numeric history features when a distance is computed across all of them.

**Ordinal encoding** assigns each level an integer. This keeps the table narrow but invents an order that may be meaningless, since nothing makes black less than blue. It is nonetheless correct when the model is told that the column is categorical, because modern boosting libraries can then split on subsets of levels rather than on a threshold, and the integer is used only as an identifier.

**Target encoding** replaces each level with a statistic of the target for rows sharing that level. This is powerful because it compresses a high-cardinality column into one informative number, and it is dangerous because a row's own label contributes to its own encoding, which leaks the answer. CatBoost's central design feature, described in Section 2.2.10, is an ordered scheme that removes exactly this leak.

This project gives each model family the encoding it actually needs rather than imposing one matrix on all of them. Ridge, k-nearest neighbours and the support vector machine receive standardised one-hot columns, because coefficient-based and distance-based methods need comparable scales and must not be given a false ordering. The decision tree, random forest and extra trees receive the same one-hot columns unscaled, because the scikit-learn tree implementations have no native categorical support. XGBoost, LightGBM and CatBoost receive ordinal codes with the four attributes declared categorical. The FT-Transformer receives an integer index per level, which it uses to look up a learned embedding.

*[Figure 6: Categorical Encoding Schemes Compared]*

### 2.2.4 Lag Features and a Cell's Own History

In a forecasting problem the most useful thing to know about a series is usually what it did last time. A lag feature encodes that directly: `lag1` is the value one period ago, `lag2` is the value two periods ago, and so on.

Richer history features can be built from the same idea. An expanding prior mean averages everything the cell has done up to now. A prior maximum records its best year so far. A first difference records how much it moved between the last two periods, and a ratio records the same movement proportionally. Between them these describe a cell's level, its recent direction and its volatility.

Two rules govern lag features and both are strict. The first is that every lag must be computed from periods strictly earlier than the one being predicted. This is obvious when stated and easy to violate in code, because a careless grouping operation will happily compute a mean that includes the current row. The second is that lag features are undefined for the first period in which a cell appears, and something has to be done about that. Filling with a median computed on the training data alone is the standard choice and is what this project does.

Lag features are also why `Year` itself is excluded from the feature set here. Tree models predict by averaging values seen in training leaves, so they cannot produce an output outside the range they saw. A raw year index is therefore worse than useless when the test year lies outside the training range by construction, which it always does in a temporal split. The drift over time has to reach the model through the lag features instead.

*[Figure 7: Building Lag Features from a Configuration's History]*

### 2.2.5 Linear Models and Ridge Regularisation

A linear model gives every feature a weight, multiplies each feature value by its weight, adds the results together with a constant offset, and reports the total as the prediction. It is the simplest useful regression model and it remains the right reference point, because the gap between it and anything more complex measures how much interaction structure the problem actually contains.

Ordinary least squares chooses the weights that minimise the sum of squared errors. It becomes unstable when the input columns are correlated with each other, because many different weight combinations then produce almost the same prediction and small changes in the data swing the solution wildly. Ridge regression adds a penalty proportional to the sum of the squared weights, which shrinks them towards zero and stabilises the solution. The strength of that penalty is the only hyperparameter, usually written alpha, and it trades fit against stability.

Ridge is a good fit for the one-hot design matrix used here, where the four attribute blocks are close to collinear with the marginal-share features derived from them. Its weights are only comparable when the columns share a scale, so it receives the standardised view.

Its structural limitation is that it cannot represent interactions. A linear model can learn that electric cells sell more and that GLC cells sell more, but it cannot learn that electric GLC cells sell disproportionately more than either fact alone would suggest. Any gap between ridge and the tree models is therefore a direct measure of how much interaction structure the task contains, which is why it is included.

### 2.2.6 Instance-Based Learning

k-nearest neighbours has no training phase. It stores the training set, and when a new case arrives it finds the k stored cases closest to it under some distance measure and averages their target values.

The method is called instance-based or lazy because all the work happens at prediction time. It assumes nothing about the shape of the relationship, which is its main theoretical attraction, and it is a useful diagnostic: a strong k-NN result would say the task is largely a matter of finding cases that look alike, while a weak one says the useful signal lies in feature combinations that a distance does not respect.

Two weaknesses apply here. The first is dimensionality. As the number of columns grows, distances between points become more similar to each other and the notion of a nearest neighbour carries less information. The one-hot encoding spreads thirty-three binary columns across the distance calculation and dilutes the eight numeric history features that carry most of the signal. The second is that averaging neighbours cannot produce a value outside the range seen in training, which limits it on a target with a long tail.

### 2.2.7 Kernel Methods and Support Vector Regression

Support vector regression fits a function that is flat within a tolerance band around the training targets, penalising only the points that fall outside it. The width of that band is a hyperparameter usually written epsilon, and points inside it contribute nothing to the loss at all, which makes the fit insensitive to small errors.

Non-linearity comes from the kernel trick. Instead of transforming the inputs into a higher-dimensional space explicitly, a kernel function computes what the inner product in that space would have been, which is far cheaper. The radial basis function kernel used here measures similarity as a decaying function of distance, so nearby points influence each other strongly and distant ones barely at all.

Support vector regression suits a training set of a few thousand rows, which is the size here, because its cost grows steeply with the number of rows and would become impractical at a much larger scale. Like the other distance-based methods it requires standardised inputs, since a radial basis distance computed on unscaled columns is dominated by whichever column happens to have the largest numbers.

### 2.2.8 Decision Trees

A decision tree splits the data repeatedly, choosing at each step the single feature and threshold that best separates the remaining cases, until the leaves are pure enough or a depth limit stops it. A prediction is made by following the splits down to a leaf and reporting the average target value of the training cases that landed there.

A single tree is the only model in this project whose decision process can be read directly. That is its value here: it establishes how much of an ensemble's advantage comes from the tree structure itself and how much comes from averaging many of them.

Its weakness is variance. Grown deep enough, a tree memorises the training data and generalises badly, and small changes in the data produce completely different trees. The two parameters that control this are the maximum depth and the minimum number of cases required in a leaf, and both were searched here.

### 2.2.9 Bagging and Random Forests

Bagging reduces the variance of an unstable model by averaging many copies of it fitted to different random samples of the data. Individual trees still overfit, but they overfit differently, so the errors partly cancel.

A random forest adds a second source of randomness on top: at every split, only a random subset of the features is considered as a candidate. This stops every tree from splitting on the same dominant feature first and decorrelates them further, which is what makes the averaging effective.

Extremely randomised trees, usually called extra trees, push the same idea one step further. Instead of searching for the best threshold on each candidate feature, they draw thresholds at random and keep the best of those draws. Each tree is weaker and faster to build, and the ensemble is less correlated. Whether that extra randomness helps depends on the data, which is why both are benchmarked here under an identical search space so that the comparison isolates the split rule and nothing else.

Both methods share one property that matters for forecasting: they predict by averaging values seen in training leaves, so they cannot produce a value outside the training range. That is harmless in this project because `Year` was excluded and because the target is a level rather than a trend.

### 2.2.10 Gradient Boosting

Boosting builds trees in sequence rather than in parallel. The first tree is fitted to the data. The second is fitted to the errors the first one made. The third is fitted to what the first two still get wrong, and so on. Each tree is small, often only three or four levels deep, and the final prediction is the sum of all of them scaled by a learning rate.

The approach concentrates effort where the model is currently failing rather than spreading it evenly, which is why it is the default choice for tabular problems. It is also easy to overfit, which is why the learning rate is kept small, the trees shallow, and the number of rounds chosen carefully.

Three boosting libraries are benchmarked here and they differ in real ways.

**XGBoost** uses second-order gradient information, meaning it uses the curvature of the loss as well as its slope when choosing splits, and it applies explicit penalties to the leaf weights. It grows trees level by level and offers a histogram-based split finder that bins continuous features for speed.

**LightGBM** grows trees leaf by leaf instead, always splitting whichever leaf promises the largest improvement wherever it sits in the tree. This produces deeper, less balanced trees for the same number of nodes and usually converges in fewer rounds. It also bundles mutually exclusive sparse features and samples rows by gradient magnitude.

**CatBoost** differs from both in two ways. It grows oblivious trees, in which every node at a given depth tests the same condition, which acts as a strong regulariser and makes prediction very fast. More importantly it uses ordered target statistics: rather than encoding a category by the mean target of all rows sharing it, which leaks that row's own label, it processes rows in a random permutation and encodes each row using only the rows before it. That mechanism is directly relevant to this project, because all four categorical features here are low-cardinality attributes whose interaction with the lag features carries the only forecastable signal in the file.

*[Figure 8: Bagging Against Boosting]*

### 2.2.11 Attention-Based Models for Tabular Data

Attention-based architectures reached tabular data much later than text or images. The FT-Transformer is the current reference design. A feature tokenizer turns each feature into a vector of fixed dimension: a numeric feature becomes its value multiplied by a learned weight plus a learned bias, and a categorical feature indexes a learned embedding table. A classification token is prepended to the resulting sequence, the sequence passes through transformer blocks combining multi-head self-attention with a feed-forward layer, and the final state of that token feeds a linear output head.

The appeal is that attention runs across features rather than across a sequence, so interactions between features are learned rather than specified. The evidence on whether this pays off is mixed and depends heavily on sample size. Two careful evaluations have found that boosted trees beat deep tabular models on most benchmarks once tuning budgets are equalised, and traced the gap to specific inductive biases: neural networks are rotation invariant in a way that hurts on tabular data, and they cope badly with uninformative features and irregular target functions. Both report that the neural advantage, where it exists, appears at large sample sizes.

With 4,984 training rows, this project sits well inside the regime where trees are expected to win, and the FT-Transformer result is reported on that understanding rather than as a failure of the architecture.

### 2.2.12 Stacking and Non-Negative Least Squares

Stacking combines several fitted models by learning how much to trust each of them. Each model produces a prediction vector on a held-out set, and a second-stage model learns the weights that best reconstruct the true values from those vectors. Those weights are then applied to the models' predictions on new data.

The version used here is deliberately simple. The weights are found by solving a least squares problem subject to every weight being at least zero, which is called non-negative least squares. The constraint matters for two reasons. It keeps the blend interpretable as a weighted opinion rather than an arbitrary linear correction, and it stops the solver from cancelling one model against another in a way that fits the held-out set and fails on new data. Weights of exactly zero are allowed and useful, since a model whose errors are already covered by the others is simply dropped.

Stacking beats its best member only when the members make different mistakes. If several models share an encoding, a target transform and a feature set, they will agree closely, and averaging them pulls the blend towards the middle of the group rather than past its leader. Section 6.7 reports that this is what happened here, and treats it as a result rather than a disappointment.

### 2.2.13 Confounding and Simpson's Paradox

Two variables are confounded when their apparent relationship is produced by a third variable that influences both. The classic symptom is that a correlation computed across all the data disagrees with the same correlation computed inside each group, and when the disagreement is strong enough to reverse the direction it is called Simpson's paradox.

This project contains a textbook instance. Across all 12.1 million rows, horsepower and base price correlate at 0.4425, which invites the reading that powerful cars cost more. Computed inside each of the seventeen car models, the same correlation is 0.0001 on average, with a per-model mean of −0.0027 and a largest magnitude anywhere of 0.0187. The explanation is that seventeen models collapse onto three price bands, and the expensive bands contain the powerful cars, so the two variables move together across bands while being independent within them.

The practical lesson is that a correlation is only interpretable once you know what it was computed across. Section 5.2.6 reports the full correlation matrix twice, pooled and within price tier, and the price-horsepower cell falling from 0.4425 to 0.0001 is the signature that identifies the confound.

### 2.2.14 Measuring Association: Eta Squared and Cramér's V

Two measures are used repeatedly in the audit and both answer the question of how strongly one column determines another.

**Eta squared** measures how much of a numeric variable's variance is explained by a categorical grouping. It runs from zero, meaning the groups have identical means, to one, meaning knowing the group tells you the value exactly. It is the natural way to ask whether a category is acting as a lookup table for a number. In this project, eta squared of base price grouped by car model is 0.7648, and a gradient booster with access to every column reaches 0.7705, which is how we established that the price-prediction framing is saturated.

**Cramér's V** measures association between two categorical variables. It is derived from the chi-squared statistic and normalised to run from zero, meaning independence, to one, meaning perfect association. It is the right tool for asking whether fuel type can be predicted from colour, because both are categories and neither has an order. In this project the largest genuine association anywhere in the file is model against turbo at 0.0600, and every measurement involving fuel type sits below 0.0018, which is the evidence that closes the classification framing.

Both measures are computed here on unit-weighted tables covering all 12.1 million rows rather than on a sample, and the fuel measurements are computed inside each year separately so that the yearly drift in the mix cannot masquerade as structure.

### 2.2.15 Data Leakage

Leakage is any situation where information that would not be available at prediction time reaches the model during training. It is the most common reason a published result fails to reproduce in practice, and the most dangerous kind is the kind the analyst created themselves.

The standard taxonomy separates leakage in training examples, where test rows contaminate the training set, from leakage in features, where a feature encodes the answer. The second kind is harder to detect because the offending feature is usually one the analyst constructed and therefore trusts.

This project documents an instance of the second kind that arises from aggregation itself. Each cell carries the mean price and mean horsepower of the vehicles inside it. Because those quantities are drawn from a fixed band determined by the car model, a cell containing n vehicles has a mean that is the average of n draws from that band, so its distance from the band centre falls in proportion to one over the square root of n. That distance therefore encodes n, which is precisely the count being predicted.

The hazard is general rather than specific to cars. Any pipeline that groups transactions into cells and then feeds a per-cell mean back as a feature for predicting that cell's size is exposed to it, and the size of the effect depends on how tight the underlying distribution is rather than on anything the analyst controls. Section 5.8 measures the channel against its theoretical value and describes the repair.

### 2.2.16 Temporal Validation

An ordinary train-test split assumes the rows are interchangeable. In a forecasting problem they are not, because the rows carry a time stamp and the model is meant to predict forward.

Three protocols are worth distinguishing. A **random split** assigns rows to train or test at random. A **group holdout** removes whole entities, so that no configuration appears in both sets. A **temporal split** trains on everything up to a cut-off date and tests on what comes after.

Only the third asks a forecasting question, and on this dataset the difference is dramatic. Each of the 1,360 configurations appears in nearly every one of the six years, so a random split shows the model a configuration's sales level during training and then asks it to recall that level, which is memory rather than forecasting. The group holdout fails for a related reason: a configuration's level is largely determined by its attributes, and the model has seen those attributes on other configurations.

Section 5.6 measures all four protocols under one fixed model and reports the results as a finding, because the spread between them is nearly three times the spread between the best and worst of the ten tuned models.

*[Figure 9: Random Split Against Temporal Split]*

### 2.2.17 Baselines in Forecasting

A forecast accuracy figure is only interpretable relative to a method that costs nothing. This is settled in the forecasting literature, where scaled error measures exist specifically to express accuracy relative to a naive method, and where large-scale competitions have repeatedly found that simple methods are difficult to beat.

Four training-free baselines are useful here. The **train mean** predicts the average of the training targets for every case, which is what an R² of zero corresponds to by definition. The **product of marginals** predicts each cell's count from the independent shares of its attributes, which tests whether the attributes interact at all. **Naive persistence** predicts that each configuration sells exactly what it sold last year, which requires no fitting whatsoever and is the reference a planner would actually have. An **oracle baseline** is given some piece of true information about the test period and shows how much that information is worth.

The oracle idea is used in this project in an unusual and productive way. Rescaling persistence by the true total for the test year is worth only 0.0206 in R², while rescaling it by the four true per-fuel growth factors is worth 0.1289. That pair of measurements converts an abstract question, namely how good is 0.984, into a concrete one, namely what fraction of the available headroom did the model capture.

### 2.2.18 Hyperparameter Optimisation

Hyperparameters are the settings a model does not learn from data: the penalty strength, the number of trees, the depth limit, the learning rate, the number of neighbours. They must be chosen from outside, and the choice often matters more than which model was picked.

Grid search tries every combination on a fixed grid and becomes impossible quickly, since the number of combinations multiplies with each parameter. Random search samples combinations at random and is usually better in practice, because most parameters do not matter much and random sampling covers the ones that do more efficiently. Bayesian optimisation is better still: it keeps a model of which regions have produced good scores and samples where good scores look likely.

Optuna, used here, implements a tree-structured Parzen estimator, which maintains two probability distributions over parameter values, one fitted to trials that scored well and one to trials that scored badly, and samples where the ratio between them is most favourable.

Two design points matter in this project. Every search maximises R² on the validation year using models fitted on the earlier training years, and the test year is never visible to the search. And the trial budgets are set per model rather than flat, because CatBoost and the FT-Transformer dominate the total cost by a wide margin.

### 2.2.19 Statistical Testing Between Models

If two models score 0.956 and 0.952 on the same test set, is the first one better? Not necessarily. On 1,343 test cells a gap that small can easily be noise.

The right test for two models scored on the same cases is a paired one, because comparing errors cell by cell is far more sensitive than comparing two summary numbers. The paired Wilcoxon signed-rank test is the standard non-parametric choice, and non-parametric matters here because the errors are strongly right-skewed and the normality assumption behind a paired t-test does not hold.

Testing many pairs raises a second problem. Comparing one model against eleven others at the five percent level would produce at least one false positive roughly forty percent of the time. The Holm step-down procedure corrects for this by sorting the p-values ascending and comparing each against a progressively less severe threshold, which controls the chance of any false positive across the whole family while being less conservative than multiplying every p-value by the number of tests.

This project specifies both procedures and then reports honestly, in Section 6.10, that the single-year test set did not permit them to be run, so the small gaps between adjacent ranks are reported as measured rather than as tested.

---

\newpage
# Chapter 3
# Literature Review

Work related to this project falls into six strands. The first is automotive demand forecasting itself, which has a long history in operations research. The second is the recent applied literature on vehicle price and sales prediction using machine learning, which is where most of the directly comparable numbers live. The third and fourth cover the two competing approaches to tabular data, gradient boosting and deep learning. The fifth covers data leakage and benchmark validity, which is unusual to find in an applied sales paper and is central to this one. The sixth covers forecast evaluation and the role of baselines. The chapter ends with a summary table and a statement of the gap this project addresses.

## 3.1 Demand Forecasting in the Automotive Industry

Vehicle demand forecasting has been studied in operations research for decades, where it is usually posed as a time-series problem on monthly or quarterly totals for a region or a nameplate. Classical treatments apply exponential smoothing or ARIMA-family models to those aggregates, and they work reasonably well because a brand-level series is smooth and long.

The difficulty in practice is that planning happens at a finer grain than the series that are easy to model. A plant needs a number for each build combination, not for the brand. Splitting a brand-level forecast down to individual configurations requires a share model, and the share model is where most of the error lives. This project addresses the same structural problem from the opposite direction, forecasting each configuration directly and treating the brand total as an emergent quantity rather than an input. Section 6.4 measures how much that choice costs, and the answer is that knowing the true brand total for the test year would have been worth only 0.0206 in R².

**ForeXGBoost [1]:** Xia and colleagues built a passenger car sales prediction system on XGBoost, combining missing-value handling with a two-stage prediction design. The work is one of the earlier demonstrations that gradient boosting suits vehicle sales data better than the classical time-series approaches that preceded it.

**Pre-purchase online search data [2]:** Wachter, Widmer and Klein predicted automotive sales from online search activity before purchase, on the argument that a buyer researches a car weeks before ordering it. The study is relevant here as an example of the external signals a real forecasting system can use and that our dataset does not contain.

**DeepFM on a big data platform [3]:** Liu and colleagues built a non-parametric DeepFM model on a large-scale platform for predicting passenger car sales. Factorisation machines combined with deep networks are designed for exactly the situation where categorical interactions matter, which is the regime our own results point to.

**Cascade model for price and time [4]:** Shymanskyi and Liaskovets proposed a cascade design that predicts both the price and the time to sale, treating the two as linked rather than separate problems.

**Hybrid deep learning for sales forecasting [5]:** Du, Feng and He proposed a hybrid deep learning model for car sales forecasting, combining sequence modelling with feature-based components.

## 3.2 Recent Studies on Vehicle Price and Sales Prediction

The applied literature on vehicle data is dominated by price prediction rather than demand forecasting, largely because used-car listing data is easier to obtain than manufacturer sales records. The results are worth reviewing because they establish what scores are considered good in this domain, and because they illustrate the reporting habit this project sets out to break.

**CatBoost with a modified CRISP-DM process [6]:** Yun and colleagues replaced the usual development stage with a comparison stage that systematically pre-processes, trains and optimises candidate models. Their best result was an R² of 0.8059 with a mean absolute error of $3,711.10, and they found that RandomSearchCV tuning considerably improved the CatBoost model's accuracy. This is the closest published match to our own winning model family.

**Hybrid clustering and ensemble learning [7]:** ElQady, Elkhayat and Amer proposed a mixed unsupervised and supervised pipeline for classifying used vehicle price ranges at scale. K-Means clustering first identified three underlying market groups with a silhouette coefficient of 0.2560, after which a balanced four-category price problem built by quartile discretisation was evaluated on 547,921 transactions with 109,585 held out for testing. The approach reached 99.81 percent accuracy against 97.10 percent for random forest and 83.72 percent for a support vector machine.

**Recurrent neural networks on BMW sales [8]:** Sasikala and colleagues analysed BMW car sales with recurrent neural networks on 50,000 samples containing model, year, price, mileage, fuel type, gearbox and colour. The reported classification accuracy was 99.6 percent, which the authors attribute to the model's ability to capture trends in consumer preference over time.

**Deep learning against traditional algorithms [9]:** Semwal and Sharma compared random forest, XGBoost, lasso regression, ridge regression and neural networks for used car price estimation. A combination of LightGBM and XGBoost produced the strongest result at an R² of 96.52 percent with the lowest error among the methods tested.

**Machine learning for resale value [10]:** Sherki and colleagues evaluated ensemble models, XGBoost, support vector regression, k-nearest neighbours, random forests, decision trees and linear regression for used car resale valuation. XGBoost performed best with an R² of 0.9373, a mean squared error of 11.66 and a mean absolute error of 1.35, and the resulting model was deployed as an Android and web application.

**Artificial neural networks on Metro Manila listings [11]:** Supleo, De Luna and Padilla built a multilayer feedforward neural network with back propagation to predict used car values in Metro Manila from web-scraped data. After hyperparameter optimisation the model reached an R² of 0.7031 with a root mean squared error of 179,402.63.

**Further price-prediction studies [13], [14], [15], [16]:** Harsha and colleagues applied ensembling models to car sales price trends. Putra and colleagues compared random forest and decision tree algorithms for car price prediction. Zhang applied LightGBM to used car pricing. Jawed, Stening and Schmidt-Thieme reported on pricing used vehicles in a production setting at Volkswagen Financial Services, which is one of the few papers in this group describing a deployed system rather than an offline experiment.

Two observations about this group of studies matter for the present work. The first is that almost all of them predict price rather than demand. Our own audit found that price prediction on the file used here is saturated, since the car model name alone explains 0.7648 of price variance, so a high R² on price would have said very little. The second is that none of these studies reports what a trivial method would have achieved on its data. An R² of 0.9373 or an accuracy of 99.6 percent is presented as the result, with no statement of the floor it should be read against.

## 3.3 Gradient Boosting on Tabular Data

Gradient-boosted decision trees remain the default for tabular prediction, and the three libraries benchmarked in this project are the three that define the field.

XGBoost [17] popularised a regularised second-order formulation with efficient histogram splitting, and it remains the most frequently reported winner in comparative studies. LightGBM [18] added leaf-wise growth with gradient-based sampling and exclusive feature bundling, which reduced training time substantially on wide data. CatBoost [19] took a different angle, addressing the target leakage that ordinary target encoding introduces by computing category statistics in a randomly permuted order, so that a row's encoding never uses its own label.

That last mechanism is directly relevant here. Every feature in this project is either a low-cardinality category or a lagged count, which is precisely the regime CatBoost was designed for, and Section 6.2 reports that it wins the benchmark outright on all six metrics.

Random forests [20] and extremely randomised trees [21] provide the bagged counterparts, trading the sequential error correction of boosting for variance reduction through averaging. Both are benchmarked here under an identical search space so that the comparison isolates the split rule rather than confounding it with other differences.

## 3.4 Deep Learning for Tabular Data

Attention-based architectures reached tabular data later than text or images, and the evidence on whether they help is more contested than in those domains.

The FT-Transformer of Gorishniy and colleagues [22] is the current reference design. Each feature, numeric or categorical, is embedded as a token, a classification token is prepended, and standard pre-norm transformer blocks let attention run across features rather than across a sequence. The appeal is that feature interactions are learned rather than specified.

Two careful evaluations have since tempered expectations. Shwartz-Ziv and Armon [23] found that boosted trees beat deep tabular models on most benchmark datasets once tuning budgets were equalised. Grinsztajn and colleagues [24] traced the gap to specific inductive biases, chiefly the rotation invariance of neural networks and their difficulty with uninformative features and irregular target functions. Both papers report that the neural advantage, where it exists, appears at large sample sizes.

With 4,984 training rows, this project sits well inside the regime where trees are expected to win. The FT-Transformer result in Section 6.2 is reported on that understanding rather than as evidence against the architecture, and Section 6.6 gives the cost figures that make the point concrete: 1,007 seconds of training for seventh place, against 1.99 seconds for third.

## 3.5 Data Leakage and Benchmark Validity

Kaufman and colleagues [25] gave the standard taxonomy of leakage in predictive modelling, distinguishing leakage in training examples from leakage in features, and noted that the second kind is harder to detect because the offending feature is usually one the analyst constructed themselves. Recent surveys of applied machine learning have found leakage to be widespread and often invisible in published results.

The specific channel documented in this project belongs to that second category. A per-group summary statistic whose sampling error encodes the group size is, as far as we are aware, not described in the demand-forecasting setting, though the mechanism is elementary once stated. It is a general hazard rather than a quirk of this dataset: any pipeline that aggregates transactions into cells and then feeds the cell's mean of some attribute back as a feature is exposed to it.

The related question of benchmark validity, meaning whether a reported comparison measures what it claims to measure, is what motivates the split-protocol experiment in Section 5.6. That experiment is not a hyperparameter choice reported for completeness. On this dataset it moves the headline number by 0.2795, which is larger than the entire spread between our best and worst tuned models.

## 3.6 Forecast Evaluation and the Role of Baselines

Hyndman and Koehler [26] argued that forecast accuracy must be reported relative to a naive method, and introduced scaled error measures for exactly that purpose. The M-competitions [27] reinforced the point empirically: across thousands of series, simple methods are difficult to beat, and complex methods that do not clear a naive benchmark are not improvements.

That literature is the reason four training-free baselines appear in this project's main results table rather than in a footnote. It is also the reason Section 6.3 reports a gain-over-persistence column, because the absolute R² and the position relative to the free baseline can disagree, and on this data they do: one model reaches an R² of 0.878 while having a mean absolute error worse than persistence.

For comparing several models on one test set, Demšar [28] recommended non-parametric tests. The paired Wilcoxon signed-rank test [29] is the standard choice for continuous errors, with Holm's step-down correction [30] for multiple comparisons.

## 3.7 Summary Table of Reviewed Literature

Table A summarises the studies most directly comparable to this work.

**TABLE A. SUMMARY OF REVIEWED LITERATURE**

| Ref | Year | Primary author | Task | Best model | Reported result | Baseline stated |
|---|---|---|---|---|---|---|
| [6] | 2026 | Yun C. C. | Car valuation forecasting | CatBoost | R² 0.8059, MAE $3,711.10 | No |
| [7] | 2026 | ElQady A. | Used-car price range classification | K-Means plus ensemble | 99.81% accuracy | No |
| [8] | 2025 | Sasikala P. | BMW sales pattern classification | RNN | 99.6% accuracy | No |
| [9] | 2025 | Semwal A. | Used car price estimation | LightGBM plus XGBoost | R² 96.52% | No |
| [5] | 2025 | Du F. | Car sales forecasting | Hybrid deep learning | Not directly comparable | No |
| [10] | 2024 | Sherki A. | Car resale value | XGBoost | R² 0.9373, MAE 1.35 | No |
| [11] | 2024 | Supleo R. B. A. | Used car price, Metro Manila | MFFNN | R² 0.7031 | No |
| [13] | 2024 | Harsha C. S. S. | Car sales price trends | Ensembling models | Not directly comparable | No |
| [3] | 2023 | Liu W. | Passenger car sales | DeepFM | Not directly comparable | No |
| [4] | 2023 | Shymanskyi V. | Price and time of sale | Cascade model | Not directly comparable | No |
| [16] | 2023 | Jawed S. | Used vehicle pricing, deployed | Production system | Not directly comparable | No |
| [14] | 2023 | Putra P. H. | Car price prediction | Random Forest | Comparative study | No |
| [15] | 2022 | Zhang H. | Used car price | LightGBM | Not directly comparable | No |
| [1] | 2020 | Xia Z. | Passenger car sales | XGBoost | Not directly comparable | No |
| [2] | 2019 | Wachter P. | Automotive sales from search data | Regression on search terms | Not directly comparable | No |
| - | 2026 | **This work** | **Configuration demand forecasting** | **CatBoost** | **R² 0.984, MAE 150 vehicles** | **Yes, persistence 0.8668** |

The last column is the one worth studying. Of the fifteen studies summarised above, none reports what a training-free method would have scored on its own data. That is not a criticism of any individual paper; it is a habit of the field. But it makes the numbers impossible to compare with each other and impossible to compare with ours. An R² of 0.9373 on a dataset where a naive method reaches 0.90 is a different achievement from the same figure on a dataset where a naive method reaches 0.20, and the reported number alone does not distinguish them.

## 3.8 Research Gap Addressed by This Work

Published benchmarks on vehicle data share five weaknesses, and this project was designed around addressing them.

**The target is not tested before it is predicted.** A column is chosen because it looks interesting and a model is fitted to it. This project tests all three obvious framings against a reference that shows what a trivial method achieves, and rejects all three with a measured reason: variance zero for sales volume, an eta squared ceiling of 0.7648 for base price, and a maximum Cramér's V of 0.0018 for fuel type.

**The split protocol is not examined.** A random split is used by default because it is the default. This project compares four protocols under one fixed model and shows that the choice moves R² from 0.9884 to 0.7089, then adopts the only protocol that asks a genuine forecasting question.

**Engineered features are trusted because the analyst built them.** This project audits its own aggregated descriptors, finds a sampling-precision channel, measures it at a correlation of −0.4825 against a theoretical −0.5, and replaces the offending features with lagged versions that a real forecaster would have.

**Results are reported without a floor.** This project places training-free baselines in the same table as the models and reports a gain-over-persistence column, which reveals that the bottom two entries do not improve on copying last year's number at all.

**Nobody asks how much signal the task contains.** This project runs an oracle decomposition showing that the year total is worth 0.0206 and the four per-fuel growth factors are worth 0.1289, which converts the abstract question of whether 0.984 is good into the concrete statement that the winner captured 90.9 percent of the headroom that existed.

To these we would add a sixth point about framing. Most published benchmarks present a single winner as though the ranking were settled. This project reports six metrics that disagree with each other below the top two entries, and treats that disagreement as a result rather than as noise to be averaged away.

---

\newpage
# Chapter 4
# Project Analysis

## 4.1 Analysis of the Problem

The problem this project set out to solve was stated simply at the beginning: forecast how many vehicles of each build configuration will sell next year, using a large public sales file. Almost every step after that statement turned out to hide a trap, and the analysis of the problem is really an account of finding them.

**The first trap is that the file does not contain a target.** A reader opening a table of twelve million vehicle sales expects to find something to predict, and there is a column called `Sales Volume` sitting there invitingly. It holds the value 1 on every row. One row is one car. A column with zero variance cannot be regressed, and the most natural target in the file evaporates on the first check. Our analysis of this problem was to profile every column before writing any modelling code, which is what surfaced it and also surfaced a second constant column, `Region`, holding the single value "Global".

**The second trap is that the remaining targets look predictable and are not.** Base price can be predicted to an R² of 0.7705, which would pass without comment in most reports. Measuring what the car model name alone explains gives 0.7648, so the model has recovered a seventeen-entry lookup table and added 0.0057. Fuel type looks like a natural classification target until its association with every other column is measured, at which point it turns out to be independent of all of them within any given year. Our analysis was to insist that every framing be tested against a reference showing what a trivial method achieves, and to reject any framing where the gap is not useful.

**The third trap is a relationship that is not there.** Horsepower and price correlate at 0.4425 across the file, which reads as an engineering fact about cars. Inside each car model the correlation is zero. Seventeen models sit on three price bands and the expensive bands hold the powerful cars, so the two variables move together across bands and are independent within them. Our analysis was to compute every correlation twice, pooled and within group, and to treat a disagreement between the two as evidence of confounding rather than as a finding.

**The fourth trap is the split.** Once aggregation produced a well-posed target, the obvious next step was a random eighty-twenty split, which gives an R² of 0.9884. That number is worthless. Each of the 1,360 configurations appears in nearly every one of the six years, so a random split shows a configuration's sales level during training and then asks the model to recall it. Our analysis was to compare four protocols under one fixed model, so that the effect of the protocol could be measured separately from the effect of the model, and the measurement decided the study.

**The fifth trap is a feature we built ourselves.** Aggregation gives each cell the mean price and mean horsepower of the cars inside it, which seems harmless and useful. Because both quantities are uniform draws from a fixed band, a cell holding n cars has a mean whose distance from the band centre shrinks as one over the square root of n, so the descriptor quietly encodes the count being predicted. Our analysis was to test the engineered features against the theoretical signature of sampling noise, which is a slope of −0.5 in log space, and to replace anything that matched.

Each of these five problems produces a plausible-looking number if left alone. That is why this project is organised as an audit followed by a benchmark rather than as a benchmark alone.

## 4.2 Why This Dataset Was Chosen

The Mercedes Global Car Sales 2020 to 2025 collection was chosen for five reasons, and one of those reasons turned into the project's main theme.

It is large. At 12,132,666 rows and 570.3 megabytes it is big enough that the aggregated table is stable and that every measurement in the audit is computed on the full population rather than a sample. Every Cramér's V, every eta squared and every marginal share reported in Chapter 5 comes from all twelve million rows.

It is at the right grain. The file records one row per vehicle with its full configuration, which is what allows a configuration-level target to be constructed by aggregation. A file that arrived pre-aggregated at brand or monthly level would have made this project impossible, because the interesting decision, namely what to group by, would already have been made by somebody else.

It carries a genuine trend. The move from petrol and diesel towards hybrid and electric runs right through the six years covered, with petrol falling from 67.96 percent of units to 24.96 percent and electric rising from nothing to 30.00 percent. That gives the forecasting problem something real to be about, and Section 5.4 shows that it is very nearly the only thing the problem is about.

It is public and versioned. The file is downloaded programmatically, so the exact version used is recoverable and the study can be repeated.

The fifth reason is the one that changed the project. The file is, on inspection, largely synthetic: prices are uniform draws inside model-keyed bands, colour and fuel are independent of everything else to within a Cramér's V of 0.001, and only the fuel mix drifts. We could have ignored that and reported a benchmark anyway. Instead we treated the audit that discovered it as the contribution, because the audit sequence is dataset-independent even though the ranking of the ten models is not. Section 6.10 states this limitation directly rather than leaving a reader to infer it.

## 4.3 Requirement Analysis

**Functional requirements.** The system must download the source file programmatically and profile it in full, recording schema, distinct counts, marginal distributions, missing cells and zero-variance columns. It must test each candidate prediction target against a reference showing what a trivial method achieves, and record the verdict for each. It must measure the correlation structure both pooled and within groups. It must aggregate the transaction log into configuration cells and verify the aggregation by asserting that the cell counts sum exactly to the original row count. It must compare candidate split protocols under one fixed model. It must construct history features from each cell's own past using only earlier periods. It must audit those features for leakage and repair anything found. It must fit ten models at defaults and again with tuned settings, combine them with a stacking fusion, and score every entry once on a frozen test year. It must compute six metrics for every entry alongside training-free baselines, and export every table and figure.

**Non-functional requirements.** The pipeline must run on a laptop-class CPU with no hardware accelerator. The 570 megabyte source file must be processed without loading it into memory in full, which means reading it in chunks and aggregating in a single streaming pass. Every random operation must be seeded so a second run reproduces the first. No data from the test year may influence any fitting step, including the imputation medians, the marginal shares and the standardiser.

**Data requirements.** The file must record one row per transaction with enough attributes to define a build configuration, and it must span enough periods that a temporal split leaves both a training range and a separate validation year before the test year. Six years was the minimum workable span here: 2020 supplies lag values but contributes no training rows of its own, 2021 to 2023 fits during the search, 2024 validates, and 2025 tests.

## 4.4 Hardware and Software Used

Everything in this project ran on a single ordinary workstation with no hardware accelerator of any kind. This shaped the study in two visible ways. It is the reason the FT-Transformer received only six tuning trials rather than forty, and it is the reason the 570 megabyte file is read in chunks rather than loaded whole.

**TABLE XXVI. HARDWARE AND SOFTWARE ENVIRONMENT**

| Component | Specification |
|---|---|
| Processor | Intel Core i7-1255U, 12th generation, 1.70 GHz base, 12 logical cores |
| Memory | 16 GB RAM |
| Graphics | None used; the entire study is CPU only |
| Operating system | Windows 11 |
| Language | Python 3.14 |
| Core libraries | pandas 3.0.5, NumPy, SciPy, scikit-learn 1.9.0 |
| Boosting libraries | XGBoost 3.4.0, LightGBM 4.7.0, CatBoost 1.2.10 |
| Deep learning | PyTorch 2.13.0, limited to four threads |
| Tuning | Optuna 4.9.0 |
| Plotting | Matplotlib, seaborn |
| Export | openpyxl for the result workbooks |
| Data source | kagglehub, for reproducible download |
| Random seed | 42, applied to every estimator, the Optuna sampler and PyTorch |

One detail in that table is worth explaining because it is counter-intuitive. PyTorch was limited to four threads rather than the twelve available, and we measured that configuration to be 38 percent faster. The reason is that the FT-Transformer here operates on very small tensors, and the cost of coordinating twelve threads exceeds the work each thread is given.

The stage timings on this machine were as follows. The streaming pass over the source file, including the full profile and the audit measurements, is the single largest fixed cost because it touches all 12.1 million rows. Aggregation and feature construction are fast once that pass is complete, since the working table is only 7,686 rows. Tuning across all ten models took 2,262.3 seconds, which is about 38 minutes, and the FT-Transformer alone accounts for 1,375.5 of those seconds despite receiving only six trials. Final fits and scoring took a further 1,131 seconds, again dominated by the transformer at 1,007.3 seconds.

## 4.5 Feasibility Study

**Technical feasibility.** Every component is available as a mature open-source library and none requires special hardware. The one genuine technical constraint is the size of the source file, which cannot be held in memory alongside a working copy on a 16 GB machine. Reading it in chunks and aggregating in a single streaming pass removes the problem entirely, and after that pass the working table is 7,686 rows, which is trivial. The heaviest remaining cost is the FT-Transformer, and reducing its trial budget kept the total within an afternoon.

**Economic feasibility.** The total cost was zero beyond hardware that already existed. The dataset is public, every library is free and open source, and no cloud compute was purchased. This matters beyond the student context, because it shows that a configuration-level forecasting system does not require a data platform. The winning model fits in 104.5 seconds and the third-placed model in 1.99 seconds, so a planner could refresh either between planning cycles on a laptop.

**Time feasibility.** A complete run takes under an hour excluding the initial streaming pass, which made it practical to re-run the pipeline whenever a design decision changed. That mattered more here than in a typical project, because the audit findings arrived one at a time and each one changed what the pipeline had to do. The split-protocol comparison in Section 5.6 and the leakage experiment in Section 5.8 both required running the same reference model several times under different conditions, and neither would have been attempted if a run took a day.

**Operational feasibility.** The output is a predicted unit count per configuration for the coming year, which is exactly the number a plant needs. Nothing in the pipeline requires the manufacturer to collect anything they do not already record, because every feature is derived from the sales history itself.

## 4.6 System Workflow

The workflow runs in one direction from the raw file to the final comparison, and Figure 10 draws it in full.

The source file is downloaded through kagglehub so the version is fixed, then read in chunks and aggregated in a single streaming pass. During that same pass the audit measurements are computed: the marginal distributions, the zero-variance check, the eta squared of price and horsepower grouped by car model, the pooled and within-model correlations, and the Cramér's V tables for every attribute pair inside every year. The audit therefore costs one pass over the data rather than several.

The aggregation groups by car model, year, colour, fuel type and turbo flag, summing the unit counts and carrying up the mean price and mean horsepower of the cars in each cell. The result is verified by asserting that the cell counts sum exactly to 12,132,666.

Sixteen features are then built. Four are the configuration attributes themselves. Six are history features derived from the cell's own past. Four are marginal shares computed from the training years only. Two are the previous year's mean price and mean horsepower, which are the repaired versions of the leaking same-year descriptors.

The frozen temporal partition is applied next and never changed again: 2021 to 2023 for fitting during the search, 2024 for validation, 2021 to 2024 for the final refit, and 2025 for the single scoring pass.

The features then fan out into four encoding views, one per model family, so that no family is handicapped by a representation built for another. Every model is first fitted at library defaults and scored, so the value of tuning can be measured. Optuna then searches each model's hyperparameters against R² on the validation year, using models fitted on the earlier years, with the test year playing no part. Each model is refitted with its selected parameters on 2021 to 2024 and scored once on 2025.

Finally the ten test-year prediction vectors are combined by a non-negative least squares stacking fusion whose weights were fitted on the validation year, and all eleven entries are scored on the same six metrics against the training-free baselines.

![Figure 10](paper_figures/Fig05_Model_Workflow.png)

**Figure 10.** The complete project workflow. Aggregated cells pass through feature construction into the frozen temporal split, then fan out into four encoding views, one per model family. Optuna selects each model's parameters on the validation year alone, every model is refit on 2021 to 2024, and the test year is predicted exactly once.

## 4.7 Design Decisions and Their Justification

Eight decisions shaped this project more than any others. Each is stated with the reason behind it, so that a reader can disagree with the reasoning rather than guess at it.

**Decision 1: audit the file completely before writing modelling code.** This is the decision the whole project rests on. Had we started with a model, the constant `Sales Volume` column would have been discovered as an error message rather than as a finding, the price framing would probably have been reported at 0.7705 without its ceiling, and the fuel framing might have been reported as a classification result. Auditing first cost one streaming pass and changed the study.

**Decision 2: reject a framing when a trivial method reaches nearly the same score.** Base price at 0.7705 against a lookup-table ceiling of 0.7648 is not a modelling result. Applying this rule consistently removed three of the four candidate targets, and Section 5.3 records each verdict with the measurement that produced it.

**Decision 3: aggregate rather than abandon.** Having rejected every row-level target, the alternative was to conclude that the file is unusable. Counts of rows do vary even when the rows themselves carry no target, so grouping by the five keys produced a well-posed problem from a file that did not contain one. The aggregation is verified rather than assumed.

**Decision 4: fit on the log of the target.** The counts span from 1 to 48,862 with a skewness of 4.886, and the largest ten percent of cells hold 65.35 percent of all units. Fitting squared error directly on that would have made the loss almost entirely about a handful of cells. Fitting on `log1p` and inverting with `expm1` keeps every reported error in real vehicles while letting the optimiser treat proportional errors equally.

**Decision 5: choose the split protocol by measurement rather than by convention.** Four protocols were compared under one fixed model. The two that score above 0.98 were rejected precisely because they score above 0.98, since a configuration recurring in every year makes those protocols a memory test. This is the single most consequential decision in the project and Section 6.8 treats it as a result in its own right.

**Decision 6: exclude `Year` from the feature set.** Tree models predict by averaging values from training leaves and cannot produce an output beyond the range they saw, so a raw year index is worse than useless when the test year lies outside the training range by construction. The drift has to reach the model through the lag features instead. The cost is that no model in this study can express a trend directly, and Section 6.10 lists that as a limitation.

**Decision 7: give each model family the encoding it needs.** The alternative was one compromise matrix for all ten models, which would have handicapped whichever families it did not suit. We chose instead to build four views and state plainly that the ranking therefore measures model plus encoding rather than model alone.

**Decision 8: place training-free baselines in the main results table.** Naive persistence costs nothing and reaches 0.8668 on this problem. Putting it in the same table as the models, rather than mentioning it in the surrounding text, is what makes the last column of Table XXXI readable and what exposes that the bottom two entries do not improve on it in mean absolute error at all.

---

\newpage
# Chapter 5
# Implementation

## 5.1 Dataset Used

The data is the public *Mercedes Global Car Sales 2020-2025* collection [12], a single comma-separated file of 12,132,666 rows and nine columns occupying 570.3 megabytes. It is downloaded programmatically so that the exact version used is recoverable. Each row represents one vehicle sold.

**TABLE I. DATASET COLUMNS AND THEIR ROLE IN THE STUDY**

| Column | Type | Distinct | Most frequent | Share | Role in this study |
|---|---|---|---|---|---|
| `Model` | Categorical | 17 | GLC | 17.23% | Grouping key; determines the price band |
| `Year` | Integer | 6 | 2023 | 18.97% | Grouping key; excluded as a feature |
| `Region` | Categorical | 1 | Global | 100.00% | **Constant, dropped** |
| `Color` | Categorical | 10 | Black | 24.99% | Grouping key; independent of all others |
| `Fuel Type` | Categorical | 4 | Petrol | 47.98% | Grouping key; the only attribute that drifts |
| `Base Price (USD)` | Numeric | - | mean $104,216.92 | - | Aggregated to a cell mean, then lagged |
| `Horsepower` | Numeric | - | mean 367.46 | - | Aggregated to a cell mean, then lagged |
| `Sales Volume` | Integer | 1 | 1 | 100.00% | **Constant, dropped** |
| `Turbo` | Categorical | 2 | Yes | 85.48% | Grouping key; interacts with `Model` only |

Two of the nine columns carry no information whatsoever. `Region` holds the single value "Global" on every row, which is unsurprising in a file described as global sales. `Sales Volume` holds the value 1 on every row, which means one row is one car. That second finding is the more consequential of the two, because it removes the most natural prediction target in the file before any modelling begins. There is nothing to regress on a column whose variance is exactly zero.

There are no missing cells anywhere in the file, which is unusual and is one of several signs, catalogued through this chapter, that the data is synthetic rather than harvested from a real transaction system.

**TABLE II. DATASET INVENTORY MEASURED FROM THE SOURCE FILE**

| Property | Value |
|---|---|
| File | `mercedes_benz_sales_2020_2025.csv` |
| Size on disk | 570.3 MB |
| Rows | 12,132,666 |
| Columns | 9 |
| Missing cells | 0 |
| Constant columns | `Region`, `Sales Volume` |
| Distinct car models | 17 |
| Distinct colours | 10 |
| Distinct fuel types | 4 |
| Distinct configurations (model x colour x fuel x turbo) | 1,360 |
| Observed configuration-years | 7,686 of 8,160 possible |
| Configurations present in all six years | 975 |
| Price bands | 3, at roughly $68k, $114k and $256k |
| Eta squared of price explained by model name | 0.7648 |
| Eta squared of horsepower explained by model name | 0.4230 |
| Horsepower-price correlation, pooled | 0.4425 |
| Horsepower-price correlation, within model, mean | −0.0027 |

## 5.2 Exploratory Data Analysis

Every measurement in this section is computed on all 12,132,666 rows rather than on a sample, in a single streaming pass over the file. Several of them changed the design of the project, and they are reported in the order they were made.

### 5.2.1 Marginal Distributions

The first step was to look at each column on its own.

**TABLE III. MARGINAL DISTRIBUTION OF THE SEVENTEEN CAR MODELS**

| Model | Units | Share | Model | Units | Share |
|---|---|---|---|---|---|
| GLC | 2,091,045 | 17.23% | GLS | 493,201 | 4.07% |
| A-Class | 1,618,309 | 13.34% | S-Class | 374,553 | 3.09% |
| GLE | 1,546,092 | 12.74% | G-Class | 217,179 | 1.79% |
| C-Class | 1,504,928 | 12.40% | CLS | 138,621 | 1.14% |
| E-Class | 1,219,554 | 10.05% | AMG A 45 | 103,309 | 0.85% |
| GLA | 1,129,266 | 9.31% | AMG C 63 | 83,158 | 0.69% |
| GLB | 883,773 | 7.28% | AMG GT | 65,720 | 0.54% |
| CLA | 564,731 | 4.66% | AMG E 63 | 53,725 | 0.44% |
| | | | AMG S 63 | 45,502 | 0.38% |

The distribution is what a reader would expect from a premium manufacturer. The mainstream sport-utility and saloon models dominate, with the GLC alone accounting for more than a sixth of all units, while the five AMG performance variants together account for under three percent.

**TABLE IV. MARGINAL DISTRIBUTION OF FUEL TYPE AND TURBO**

| Attribute | Value | Units | Share |
|---|---|---|---|
| Fuel Type | Petrol | 5,821,366 | 47.98% |
| Fuel Type | Diesel | 2,571,699 | 21.20% |
| Fuel Type | Hybrid | 2,374,855 | 19.57% |
| Fuel Type | Electric | 1,364,746 | 11.25% |
| Turbo | Yes | - | 85.48% |
| Turbo | No | - | 14.52% |
| Color | Black (most frequent of ten) | - | 24.99% |

The fuel figures in Table IV are totals across all six years and they conceal the most important structure in the whole file. Petrol looks dominant at 47.98 percent overall, but that average hides a collapse from 67.96 percent in 2020 to 24.96 percent in 2025. Section 5.4 is devoted to this, because it turns out to be very nearly the only forecastable thing in the dataset.

![Figure 11](paper_figures/Fig01_Marginals.png)

**Figure 11.** Marginal distributions of every categorical column, measured on all 12,132,666 rows.

### 5.2.2 Units Sold by Year

**TABLE V. ROWS AND UNITS BY YEAR**

| Year | Units sold | Share of all units | Ratio to previous year |
|---|---|---|---|
| 2020 | 1,776,180 | 14.64% | - |
| 2021 | 2,039,570 | 16.81% | 1.148 |
| 2022 | 2,000,390 | 16.49% | 0.981 |
| 2023 | 2,301,289 | 18.97% | 1.150 |
| 2024 | 2,111,247 | 17.40% | 0.917 |
| 2025 | 1,903,990 | 15.69% | 0.902 |
| **Total** | **12,132,666** | **100%** | |

The yearly total rises and falls with no trend. It climbs by 14.8 percent into 2021, falls slightly, climbs 15.0 percent into 2023, and then falls in both of the last two years. There is no growth curve to extrapolate here, and Section 6.4 shows that this wandering level accounts for very little of the forecasting difficulty: knowing the true 2025 total in advance would have been worth only 0.0206 in R².

![Figure 12](paper_figures/Fig02_Units_By_Year.png)

**Figure 12.** Total units sold per year. The level rises and falls with no trend, the year-on-year ratios being 1.148, 0.981, 1.150, 0.917 and 0.902.

### 5.2.3 The Two Constant Columns

Two columns failed the variance check outright.

`Region` contains the string "Global" on all 12,132,666 rows. It is a label describing the file rather than a property distinguishing one sale from another, and it was dropped.

`Sales Volume` contains the integer 1 on all 12,132,666 rows. A reader encountering a column with that name in a sales file will reasonably assume it holds a quantity, and it does not. Its mean is 1, its standard deviation is 0, its minimum is 1 and its maximum is 1. Dropping it is forced rather than chosen, and its constancy is what makes aggregation necessary later: the only way to recover a quantity from this file is to count rows.

### 5.2.4 Price Bands

Base price has a mean of $104,216.92 and runs from $35,000 to $411,246, which sounds like a continuous distribution across a premium range. It is not. Grouping by car model shows that seventeen models collapse onto exactly three bands, and every model within a band shares its mean, standard deviation, minimum and maximum price to three significant figures.

**TABLE VI. PRICE BANDS AND THEIR MEMBER MODELS**

| Band | Mean price | Range | Member models | Count |
|---|---|---|---|---|
| Tier 1 | approx. $68,000 | $35,000 to $105,748 | A-Class, C-Class, CLA, CLS, E-Class, GLA, GLB | 7 |
| Tier 2 | approx. $114,000 | $60,000 to $176,247 | GLC, GLE | 2 |
| Tier 3 | approx. $256,000 | $120,004 to $411,246 | AMG A 45, AMG C 63, AMG E 63, AMG GT, AMG S 63, G-Class, GLS, S-Class | 8 |

Within each band, price is a uniform draw. That is the second clear indication that the file is generated rather than observed, and it has a direct modelling consequence: the variance of price that is not explained by the model name is uniform noise and is unlearnable by construction. Any model predicting price is competing for a residual that contains nothing.

![Figure 13](paper_figures/Fig08_Price_Tiers.png)

**Figure 13.** Base price by car model. Seventeen models collapse onto three bands, and every model inside a band shares its distribution to three significant figures.

### 5.2.5 Simpson's Paradox in the Horsepower-Price Relationship

Across all 12,132,666 rows, horsepower and base price correlate at 0.4425. Read on its own, that figure says powerful cars cost more, which is a believable statement about cars and would pass without comment in most reports.

Computed inside each of the seventeen car models, the same correlation vanishes.

**TABLE VII. HORSEPOWER-PRICE CORRELATION WITHIN EACH CAR MODEL**

| Model | Correlation | Model | Correlation |
|---|---|---|---|
| A-Class | −0.0016 | E-Class | +0.0026 |
| AMG A 45 | −0.0051 | G-Class | −0.0026 |
| AMG C 63 | −0.0002 | GLA | +0.0015 |
| AMG E 63 | −0.0116 | GLB | +0.0022 |
| AMG GT | −0.0187 | GLC | −0.0004 |
| AMG S 63 | −0.0028 | GLE | −0.0007 |
| C-Class | −0.0050 | GLS | −0.0017 |
| CLA | −0.0100 | S-Class | +0.0028 |
| CLS | +0.0046 | **Mean** | **−0.0027** |

The mean across the seventeen models is −0.0027 and the largest magnitude anywhere is 0.0187, on the AMG GT. Nowhere in the file does horsepower predict price once the car model is known.

The explanation is the tier structure from Section 5.2.4. Seven models sit near $68,000, two near $114,000 and eight near $256,000, and the expensive bands also contain the powerful cars. Price and power therefore move together across bands while being completely independent within them. This is Simpson's paradox in textbook form, and it means the only honest statement about the pair is that they are unrelated once the model name is known.

**TABLE VIII. VARIANCE EXPLAINED BY CAR MODEL NAME**

| Target | Grouped by | Eta squared |
|---|---|---|
| Base Price (USD) | Model | 0.7648 |
| Horsepower | Model | 0.4230 |

Table VIII is the measurement behind the confound. The car model name explains 76.5 percent of price variance and 42.3 percent of horsepower variance, so it is a strong common cause of both, which is exactly the condition that produces a spurious correlation between them. It is also the measurement that closes the price-prediction framing in Section 5.3.2.

![Figure 14](paper_figures/Fig07_Simpsons_Paradox.png)

**Figure 14.** Horsepower against price, coloured by car model. The upward slope exists entirely between the three price bands; inside each model the cloud is flat.

### 5.2.6 The Correlation Matrix, Pooled and Within Tier

To make the confound visible in one place, the full correlation matrix was computed twice: once pooled across all rows and once within price tier.

**TABLE IX. CORRELATION MATRIX POOLED ACROSS ALL ROWS**

| | Year | Base Price | Horsepower | Turbo | Electric | Hybrid | Tier index |
|---|---|---|---|---|---|---|---|
| **Year** | 1.000 | 0.086 | 0.002 | 0.001 | 0.313 | 0.289 | 0.003 |
| **Base Price** | 0.086 | 1.000 | **0.443** | 0.028 | 0.027 | 0.025 | 0.715 |
| **Horsepower** | 0.002 | **0.443** | 1.000 | 0.018 | −0.001 | 0.001 | 0.438 |
| **Turbo** | 0.001 | 0.028 | 0.018 | 1.000 | 0.000 | 0.001 | 0.027 |
| **Electric** | 0.313 | 0.027 | −0.001 | 0.000 | 1.000 | −0.176 | 0.000 |
| **Hybrid** | 0.289 | 0.025 | 0.001 | 0.001 | −0.176 | 1.000 | 0.000 |
| **Tier index** | 0.003 | 0.715 | 0.438 | 0.027 | 0.000 | 0.000 | 1.000 |

**TABLE X. CORRELATION MATRIX COMPUTED WITHIN PRICE TIER**

| | Year | Base Price | Horsepower | Turbo | Electric | Hybrid | Tier index |
|---|---|---|---|---|---|---|---|
| **Year** | 1.000 | 0.200 | 0.000 | 0.002 | 0.314 | 0.290 | 0.003 |
| **Base Price** | 0.200 | 1.000 | **0.000** | 0.001 | 0.062 | 0.057 | 0.004 |
| **Horsepower** | 0.000 | **0.000** | 1.000 | 0.007 | −0.001 | 0.000 | 0.168 |
| **Turbo** | 0.002 | 0.001 | 0.007 | 1.000 | 0.000 | 0.001 | 0.031 |
| **Electric** | 0.314 | 0.062 | −0.001 | 0.000 | 1.000 | −0.176 | 0.000 |
| **Hybrid** | 0.290 | 0.057 | 0.000 | 0.001 | −0.176 | 1.000 | 0.000 |
| **Tier index** | 0.003 | 0.004 | 0.168 | 0.031 | 0.000 | 0.000 | 1.000 |

The price against horsepower cell falls from 0.443 to 0.000 between the two tables. Nothing else of substance changes. That single cell moving to zero while everything around it stays put is the signature of confounding rather than of a weak relationship, and it is the clearest visual argument in the project for computing correlations within groups as a matter of routine.

Two other things in these tables are worth noting. The correlation between price and the tier index is 0.715 pooled and 0.004 within tier, which is simply the tier index doing its job. And the only pair with a genuine signal anywhere in the matrix is year against the electric indicator at 0.313 and against the hybrid indicator at 0.289. That is the fuel transition, and it survives conditioning on the price tier because it has nothing to do with price.

![Figure 15](paper_figures/Fig06_Correlation_Matrix.png)

**Figure 15.** Correlation matrix computed pooled on the left and within price tier on the right. The price-horsepower cell falls from 0.4425 to 0.0001.

## 5.3 The Structural Audit and the Rejected Framings

Before adopting the aggregated target, we tested the three framings a reader would expect from this file. All three failed, for three different reasons, and we regard documenting them as a contribution rather than as preliminary work.

### 5.3.1 Predicting Sales Volume

This is the framing the column name invites and it is ill-posed. `Sales Volume` is constant at 1 across all 12,132,666 rows, so its variance is exactly zero. There is no residual to explain and no regression to fit. R² is undefined because its denominator is zero.

### 5.3.2 Predicting Base Price

This framing is possible and empty, which is a more interesting failure.

A histogram gradient booster given access to every other column in the file reaches an R² of 0.7705 on base price. In isolation that is a publishable-looking figure for a price model. The reference that makes it meaningless is in Table VIII: the car model name alone explains an eta squared of 0.7648 of price variance. The booster has therefore recovered a seventeen-entry lookup table and added 0.0057 on top of it.

The remaining variance is not merely difficult. It is unlearnable by construction, because price inside each band is a uniform draw and uniform noise contains no information about anything. A model can never do better here than the tier ceiling plus rounding, and reporting 0.7705 without the 0.7648 next to it would have been straightforward and would have been misleading.

### 5.3.3 Predicting Fuel Type

This framing is the natural classification task on the file and it fails outright.

We closed it with an association test rather than a fitted classifier, because the association is what the framing actually depends on. If fuel type is independent of every other column, then no classifier can do better than the marginal distribution, regardless of how it is built.

Cramér's V was computed on unit-weighted contingency tables covering all 12.1 million rows, and critically it was computed inside each year separately, so that the yearly drift in the fuel mix could not masquerade as conditional structure. That gives eighteen measurements: three attributes crossed with fuel type in each of six years. Not one of the eighteen exceeds 0.0018.

For scale, the one genuine interaction in the entire file, car model against turbo, sits at 0.0600, which is more than thirty times larger and is itself a weak association. Nothing in this file conditions fuel type, so the best available predictor is the year's own marginal, which is a lookup table rather than a model. A fitted classifier confirms this directly: it reaches 49.54 percent accuracy against a majority-class rate of 48.01 percent, which is chance.

### 5.3.4 Association Between Every Attribute Pair

**TABLE XI. ASSOCIATION BETWEEN CONFIGURATION ATTRIBUTES, CRAMÉR'S V ON UNIT-WEIGHTED TABLES**

| Pair | Cramér's V | p | Reading |
|---|---|---|---|
| `Model` x `Turbo` | 0.0600 | approx. 0 | The one genuine interaction in the file |
| `Model` x `Fuel Type` | 0.0040 | 2.9 x 10⁻⁹⁵ | Statistically detectable, practically nil |
| `Model` x `Color` | 0.0012 | 0.080 | Independent |
| `Color` x `Turbo` | 0.0011 | 0.133 | Independent |
| `Color` x `Fuel Type` | 0.0008 | 0.584 | Independent |
| `Fuel Type` x `Turbo` | 0.0004 | 0.591 | Independent |

The single real interaction is model against turbo, driven by the five AMG performance variants and the G-Class running turbo on roughly 95 percent of units against roughly 85 percent for the regular range. Everything else in the table is indistinguishable from independence.

Table XI also illustrates a point worth making in a report of this kind. The model against fuel type pair has a p-value of 2.9 times ten to the power of minus 95, which is as significant as a result can be, and a Cramér's V of 0.0040, which is nothing at all. With 12.1 million rows almost any deviation from perfect independence becomes statistically significant, so a p-value carries no information about whether an association is large enough to use. The effect size is what matters, and that is why this section reports V rather than significance.

![Figure 16](paper_figures/Fig10_Independence.png)

**Figure 16.** Cramér's V between fuel type and each other attribute, computed inside each year separately on unit-weighted tables covering all 12,132,666 rows. Every one of the eighteen values is below 0.002, against 0.0600 for the one genuine interaction in the file.

### 5.3.5 The Verdict on All Four Framings

**TABLE XII. THE THREE OBVIOUS FRAMINGS, ALL TESTED AND ALL REJECTED**

| Framing | Task | Model score | Reference | Verdict |
|---|---|---|---|---|
| Predict `Sales Volume` | Regression | - | variance = 0 | **Ill-posed.** The column is constant at 1 |
| Predict `Base Price (USD)` | Regression | R² = 0.7705 | eta squared (Model) = 0.7648 | **Saturated.** Recovers a tier lookup and adds 0.0057 |
| Predict `Fuel Type` | Classification | accuracy = 0.4954 | majority = 0.4801 | **No signal.** Max Cramér's V of 0.0018 across 18 tests |
| **Predict units per configuration** | **Regression** | **see Chapter 6** | **persistence = 0.8668** | **Well-posed after aggregation** |

Three of the four rows in Table XII could have been turned into a paper with a respectable-looking headline number. The price row in particular would have produced "R² of 0.77 on vehicle price prediction" with no obvious sign to a reader that the figure is a lookup table. Rejecting them is the main analytical work of this project.

## 5.4 The Fuel Transition: What There Is To Learn

Having established a well-posed target, the next question was what about it is actually forecastable. The answer turned out to be unusually clean, and it is the single most useful fact in this report for interpreting Chapter 6.

Of the four configuration attributes, only fuel type has a mix that changes over time.

**TABLE XIII. FUEL MIX BY YEAR AS A PERCENTAGE OF UNITS SOLD**

| Year | Petrol | Diesel | Hybrid | Electric |
|---|---|---|---|---|
| 2020 | 67.96 | 30.04 | 2.00 | 0.00 |
| 2021 | 61.98 | 28.00 | 8.01 | 2.01 |
| 2022 | 54.99 | 24.99 | 15.00 | 5.02 |
| 2023 | 45.01 | 19.96 | 25.00 | 10.03 |
| 2024 | 35.00 | 15.02 | 30.03 | 19.96 |
| 2025 | 24.96 | 10.03 | 35.01 | 30.00 |
| **Swing** | **−43.00** | **−20.01** | **+33.01** | **+30.00** |

Petrol falls by 43 percentage points across six years and electric rises from nothing to 30 percent. These are enormous movements, and they are close to linear, which is itself another sign that the data is generated.

**TABLE XIV. LARGEST SHARE SWING BY ATTRIBUTE ACROSS SIX YEARS**

| Attribute | Largest share swing, percentage points | Interpretation |
|---|---|---|
| Fuel Type | 43.00 | A real and forecastable transition |
| Model | 2.01 | Sampling noise |
| Color | 0.07 | Stationary |
| Turbo | 0.03 | Stationary |

Table XIV is the comparison that matters. Fuel moves by 43 points while nothing else moves by more than about two, and the colour and turbo shares are stationary to within a tenth of a percentage point across six years and twelve million vehicles. Three of the four attributes are, for forecasting purposes, frozen.

The consequence appears immediately in the baseline.

**TABLE XV. PERSISTENCE PERFORMANCE BROKEN OUT BY FUEL TYPE**

| Fuel type | Persistence R² on 2025 | Share movement 2024 to 2025 |
|---|---|---|
| Hybrid | 0.9925 | 30.03% to 35.01%, nearly stable |
| Petrol | 0.6104 | 35.00% to 24.96%, collapsing |
| Diesel | 0.4438 | 15.02% to 10.03%, collapsing |

Naive persistence, which simply copies each configuration's 2024 count into 2025, scores 0.9925 on hybrid cells and 0.4438 on diesel cells. It fails precisely where the mix is moving and nowhere else. This is not a coincidence: persistence assumes the mix is stationary, so it is exactly correct on the stationary attributes and exactly wrong in proportion to how fast an attribute is drifting.

That observation led to the decisive measurement of the whole project. If persistence fails only because of the fuel transition, then handing it the true transition should repair it completely.

**TABLE XVI. THE FOUR PER-FUEL GROWTH FACTORS FOR 2025**

| Fuel type | Growth factor, 2024 to 2025 |
|---|---|
| Diesel | 0.6021 |
| Petrol | 0.6433 |
| Hybrid | 1.0516 |
| Electric | 1.3556 |

Rescaling each cell's persistence prediction by the true 2025 grand total lifts R² from 0.8668 only to 0.8873, so knowing the year level is worth almost nothing. Rescaling instead by the four factors in Table XVI lifts it to 0.9957, with mean absolute error falling from 434.5 vehicles to 78.8.

The task is therefore, almost exactly, the problem of estimating four numbers. Every strong model in Chapter 6 is estimating those four growth factors, and the models that score highest are the ones that estimate them best. Section 6.4 uses this to state precisely how much of the available headroom each model captured.

![Figure 17](paper_figures/Fig09_Fuel_Transition.png)

**Figure 17.** Left: fuel shares move sharply and almost linearly across the six years. Centre: the largest share swing for each of the four attributes on a logarithmic axis. Right: persistence R² broken out by fuel type, showing that the baseline fails precisely on the fuel types whose share is changing.

## 5.5 Aggregation and Target Construction

Individual rows carry no learnable target, but counts of rows do. Grouping the file by car model, year, colour, fuel type and turbo flag produces cells whose unit counts vary enormously, and demand exists at that level even though it does not exist at the row level.

The aggregation drops the two constant columns, groups by the five keys, sums the unit counts, and carries up the mean price and mean horsepower of the cars inside each cell. It is verified by asserting that the resulting cell counts sum exactly to the original row count of 12,132,666. The result is 7,686 cells built from 1,360 distinct configurations observed across six years, of a possible 8,160 configuration-years, and 975 configurations are present in all six years.

**TABLE XVII. TARGET DISTRIBUTION ACROSS THE 7,686 CONFIGURATION CELLS**

| Statistic | Units |
|---|---|
| Count of cells | 7,686 |
| Mean | 1,578.5 |
| Standard deviation | 3,721.2 |
| Minimum | 1 |
| 5th percentile | 4 |
| 25th percentile | 53 |
| Median | 296 |
| 75th percentile | 1,264 |
| 95th percentile | 8,019.8 |
| Maximum | 48,862 |
| Skewness | 4.886 |
| Cells selling fewer than 10 units | 713 |
| Share of all units held by the largest 10% of cells | 65.35% |

The target is heavily right-skewed. The mean of 1,578.5 is more than five times the median of 296, which is the classic signature of a long tail, and the skewness statistic of 4.886 confirms it. The largest cell sells 48,862 vehicles while 713 cells sell fewer than ten, so the target spans more than four orders of magnitude.

**TABLE XVIII. DEMAND TIER COUNTS**

| Tier | Cells |
|---|---|
| Low | 2,574 |
| Medium | 2,550 |
| High | 2,562 |

Splitting the cells into three equal-frequency demand tiers gives almost exactly a third in each, which confirms that the skew is a property of the magnitudes rather than of the counts: there are plenty of cells at every level, but the levels themselves are spread across four orders of magnitude.

This distribution is why every model in the study is fitted on `log1p(units)` with predictions inverted through `expm1` and clipped at zero before any metric is computed. Fitting squared error directly on the raw counts would have made the loss almost entirely about the handful of very large cells, since a single cell selling forty thousand vehicles contributes more squared error than several hundred small cells combined. Fitting in log space treats a proportional error the same wherever it occurs, while inverting before scoring keeps every reported number in real vehicles.

![Figure 18](paper_figures/Fig03_Target_Distribution.png)

**Figure 18.** Distribution of units per configuration cell, raw and after the `log1p` transform. The transform is what makes a single loss function work across a range spanning four orders of magnitude.

---
## 5.6 Data Splitting

The splitting decision is the most consequential one in this project, so it was measured instead of assumed. Holding a single reference gradient booster fixed and changing only the protocol produces the following.

**TABLE XIX. THE FOUR SPLIT PROTOCOLS COMPARED UNDER ONE FIXED MODEL**

| Protocol | Train rows | Test rows | R² | MAE | What it actually asks |
|---|---|---|---|---|---|
| Random 80/20 | 6,148 | 1,538 | 0.9884 | 156.1 | Recall a level seen in training |
| Group holdout, unseen configuration | 6,136 | 1,550 | 0.9859 | 142.0 | Infer a level from attributes seen elsewhere |
| Temporal, train up to 2024, test 2025 | 6,343 | 1,343 | 0.7089 | 689.2 | **Forecast a genuinely unknown year** |
| Temporal, train up to 2023, test 2025 | 4,988 | 1,343 | 0.1764 | 1179.0 | Forecast two years ahead |

Nothing changed between these four rows except the rule for deciding which cells go where. The same model, the same features and the same evaluation code produced results ranging from 0.1764 to 0.9884.

The first two figures are near perfect and worthless. Each of the 1,360 configurations recurs in nearly every one of the six years, so a random split lets a model see that configuration's sales level during training and then asks it to recall the level rather than forecast it. The group holdout fails for a related reason: a configuration's level is largely determined by its attributes, and the model has seen those attributes on other configurations, so removing whole configurations does not remove the information.

The fourth row is instructive in the other direction. Training only up to 2023 while still testing on 2025 collapses to 0.1764, because the model must now bridge a two-year gap during which the fuel mix moved by roughly twenty percentage points. That single number is a preview of Section 5.4's finding: the forecasting difficulty on this data is almost entirely the fuel transition, and doubling the horizon roughly doubles how much of it the model has to extrapolate through.

Only the temporal protocols ask for a quantity that is genuinely unknown at training time, and the one-year-ahead version is the realistic planning horizon. We therefore fix a single three-way temporal partition and freeze it for the rest of the study.

**TABLE XX. THE FROZEN TEMPORAL PARTITION**

| Partition | Years | Cells | Purpose |
|---|---|---|---|
| Lag source | 2020 | - | Supplies lag values; contributes no training rows |
| Train, search phase | 2021 to 2023 | 3,637 | Fits models during the hyperparameter search |
| Validation | 2024 | 1,347 | Selects hyperparameters; fits the fusion weights |
| Train, final refit | 2021 to 2024 | 4,984 | Fits each tuned model once |
| Test | 2025 | 1,343 | Scored exactly once, at the very end |

The year 2020 supplies lag values but contributes no training rows of its own, because its own lags are undefined. Every feature is derived only from rows strictly earlier than the year being predicted, and this applies to the marginal shares, the imputation medians and the standardiser as well as to the obvious lag columns.

![Figure 19](paper_figures/Fig04_Splits_And_Baselines.png)

**Figure 19.** Left: the same model under four split protocols. Right: four training-free baselines on the temporal protocol. Only the split changes between the four bars on the left, so every difference is caused by the protocol.

## 5.7 Feature Engineering

Sixteen features are built for each configuration cell. They fall into four groups.

**TABLE XXI. THE SIXTEEN FEATURES**

| Feature | Kind | Group | Description |
|---|---|---|---|
| `Model` | Categorical | Attribute | The car model, 17 levels |
| `Color` | Categorical | Attribute | The paint colour, 10 levels |
| `Fuel Type` | Categorical | Attribute | Petrol, diesel, hybrid or electric |
| `Turbo` | Categorical | Attribute | Turbocharged or not |
| `lag1` | Numeric | History | Units sold by this cell one year ago |
| `lag2` | Numeric | History | Units sold by this cell two years ago |
| `prior_mean` | Numeric | History | Expanding mean of all earlier years |
| `prior_max` | Numeric | History | Largest count in any earlier year |
| `delta1` | Numeric | History | First difference between the last two years |
| `ratio1` | Numeric | History | Ratio between the last two years |
| `share_Model` | Numeric | Marginal | Share of units held by this model in training years |
| `share_Color` | Numeric | Marginal | Share of units held by this colour |
| `share_Fuel Type` | Numeric | Marginal | Share of units held by this fuel type |
| `share_Turbo` | Numeric | Marginal | Share of units held by this turbo state |
| `lag_price` | Numeric | Lagged descriptor | Previous year's mean price for this cell |
| `lag_hp` | Numeric | Lagged descriptor | Previous year's mean horsepower for this cell |

The six history features are the ones that carry most of the signal. Between them they describe a cell's level through `lag1` and `prior_mean`, its recent direction through `delta1` and `ratio1`, and its historical ceiling through `prior_max`. All six are computed strictly from years earlier than the one being predicted.

The four marginal shares are computed on the training years only. They give the model a sense of how common each attribute value is without letting any information from the test year reach it.

The two lagged descriptors are the repaired versions of the leaking same-year cell means, and Section 5.8 explains why the repair was necessary.

`Year` itself is deliberately excluded. Tree models predict by averaging values from training leaves and cannot produce an output beyond the range they saw, so a raw year index is worse than useless when the test year lies outside that range by construction. The drift over time has to reach the model through the lag features instead.

Missing values occur only for a configuration's first observed year, when its lags are undefined. They are filled with medians computed on the training partition alone.

**TABLE XXII. TRAINING-SET MEDIANS USED FOR IMPUTATION**

| Feature | Median |
|---|---|
| `lag_price` | $113,000 |
| `lag_hp` | 408.1 |
| `lag1` | 264 |
| `lag2` | 228 |
| `prior_mean` | 214.25 |
| `prior_max` | 274.5 |
| `delta1` | 14 |
| `ratio1` | 1.1457 |
| `share_Model` | 0.0404 |
| `share_Color` | 0.0800 |
| `share_Fuel Type` | 0.2328 |
| `share_Turbo` | 0.8548 |

The one-hot column set is unioned across all four partitions and reindexed so that every split presents identical columns, and the standardiser is fitted on the training partition only. It is refitted separately for the tuning stage so that the validation year never contributes to the scaling used during the search.

## 5.8 The Sampling-Precision Leakage Audit

One feature pair had to be removed, and the reason generalises well beyond this dataset.

Aggregation gives each cell the mean price and mean horsepower of the vehicles inside it. That seems harmless. Because price and horsepower are uniform draws from a fixed band determined by the car model, a cell containing n vehicles has a mean that is the average of n draws from that band, so its distance from the band centre falls in proportion to one over the square root of n.

That distance therefore encodes n, which is the very count being predicted. A model given the cell's mean price is being handed a noisy but usable measurement of the cell's size, and it will use it.

The signature of this effect is precise enough to test against. Under pure sampling noise the logarithm of the deviation should fall with the logarithm of the count at a slope of exactly −0.5.

**TABLE XXIII. LEAKAGE SIGNATURE MEASURED AGAINST THEORY**

| Descriptor | Correlation, log deviation against log count | Fitted slope | Theoretical slope |
|---|---|---|---|
| `mean_price` in the same year | −0.3871 | −0.217 | −0.5 |
| `mean_hp` in the same year | −0.4825 | −0.294 | −0.5 |

The measured correlations of −0.3871 and −0.4825 sit below the theoretical −0.5, and the attenuation is expected for two reasons: the band centre is itself estimated from the same cells, and the cells also vary genuinely across years for reasons unrelated to sampling. The channel is nonetheless clearly present, and the horsepower figure of −0.4825 is close enough to the theoretical value that its cause is not in doubt.

The fix is simple and is what a real forecaster would do anyway: use the previous year's cell descriptors, which are known at prediction time, rather than the same year's, which are not.

**TABLE XXIV. EFFECT OF THE LEAK UNDER A FIXED REFERENCE MODEL**

| Feature set | R² | Reading |
|---|---|---|
| Descriptors dropped entirely | 0.8552 | The descriptors carry legitimate signal worth 0.0459 |
| Lagged descriptors, previous year | 0.9011 | **Adopted.** Retains the signal, removes the channel |
| Same-year descriptors, leaking | 0.9048 | The leak is worth 0.0037 |

The leak is worth 0.0037 in R², which is small. It is reported anyway for three reasons. It was measured rather than assumed. The corrected features are what every result in Chapter 6 uses, so the reader knows which version produced the leaderboard. And the mechanism is a general hazard: any pipeline that groups transactions into cells and then feeds a per-cell mean back as a feature for predicting that cell's size is exposed to it, and the size of the effect depends on how tight the underlying distribution is rather than on anything the analyst controls. On a dataset with narrower bands the same channel could be worth a great deal more.

![Figure 20](paper_figures/Fig11_Leakage_Signature.png)

**Figure 20.** Left and centre: the deviation of each cell's mean from its band centre falls with cell size, which is the signature of sampling error. Right: R² under three feature sets, showing that the leak is worth 0.0037 and that the lagged replacement retains almost all of the legitimate signal.

## 5.9 The Ten Models

Every model predicts `log1p(units)` and every prediction is inverted with `expm1` and clipped at zero before any metric is computed, so all reported errors are in real vehicles. All ten consume the same frozen partition and the same sixteen features, but each family receives the encoding it actually needs.

**TABLE XXV. THE TEN MODELS, THEIR FAMILIES AND ENCODINGS**

| # | Model | Family | Encoding | Why it is in the study |
|---|---|---|---|---|
| 1 | Ridge Regression | Linear | One-hot, standardised | Measures how much of the task is a weighted sum |
| 2 | k-Nearest Neighbours | Instance-based | One-hot, standardised | Tests whether similar cells behave alike |
| 3 | Support Vector Machine | Kernel | One-hot, standardised | Non-linearity without a tree structure |
| 4 | Decision Tree | Single tree | One-hot, raw | Interpretable reference; isolates the ensemble effect |
| 5 | Random Forest | Bagged trees | One-hot, raw | Standard strong tabular baseline |
| 6 | Extra Trees | Bagged trees | One-hot, raw | Isolates the effect of split randomisation |
| 7 | XGBoost | Boosting | Ordinal, categorical declared | Most often reported winner in comparative studies |
| 8 | LightGBM | Boosting | Ordinal, categorical declared | Tests leaf-wise against level-wise growth |
| 9 | CatBoost | Boosting | Ordinal, via `cat_features` | Ordered target statistics suit this feature set |
| 10 | FT-Transformer | Attention | Tokenised embeddings | The deep-tabular entry |

### 5.9.1 Ridge Regression

Ridge regression is the linear reference point, included so that a reader can see how much of the task is captured by a weighted sum of the features and how much requires structure. It fits least squares with an L2 penalty on the coefficients, which stabilises the solution when the design matrix has correlated columns, as it does here because the four attribute blocks are close to collinear with the marginal shares derived from them.

The only hyperparameter is the penalty strength alpha, searched on a logarithmic grid from ten to the minus three up to ten to the three. Ridge cannot represent interactions, so any gap between it and the tree models is a direct measure of how much interaction structure the task contains.

**Result.** R² 0.895, mean absolute error 534 vehicles, RMSE 937, median absolute error 177, sMAPE 62.8, log-space R² 0.868. Ninth of eleven on R² but last on every other metric, which is the signature of a model that gets the large cells roughly right and almost every individual cell wrong.

### 5.9.2 k-Nearest Neighbours

The k-nearest-neighbours regressor predicts a cell by averaging the units of the most similar cells in the training years, with similarity measured as Euclidean distance in the standardised one-hot space. It does no fitting at all beyond storing the training set.

It is included as a diagnostic. A strong result would indicate that the task is largely a matter of finding cells that look alike; a weak one indicates that the useful signal lies in feature combinations that distance does not respect. We searched the neighbour count from 2 to 40 and the weighting scheme over uniform and inverse-distance.

**Result.** R² 0.878, MAE 444 vehicles, RMSE 1010, MedAE 122, sMAPE 47.6, log-space R² 0.922. Its gain over naive persistence is 0.011, the smallest in the study, and its mean absolute error is worse than persistence's 434.4, so on the metric a planner would use it does not improve on copying last year's count at all.

### 5.9.3 Support Vector Machine

Support vector regression fits a function that is flat within an epsilon-insensitive tube around the training targets, penalising only points outside it, with non-linearity supplied by a radial basis function kernel. It suits a training set of five thousand rows, a size at which its steep scaling is not yet a problem.

We searched the regularisation strength C from 0.1 to 300 on a log scale, the kernel coefficient gamma over the `scale` and `auto` heuristics, and the tube width epsilon from 0.01 to 0.5 on a log scale. Because the target is in log space, epsilon is effectively a tolerance in relative rather than absolute units, which suits a variable spanning four orders of magnitude.

**Result.** R² 0.898, MAE 342 vehicles, RMSE 924, MedAE 95, sMAPE 46.5, log-space R² 0.922. It is the strongest of the three dense one-hot models on absolute error, beating ridge by 192 vehicles despite scoring only 0.003 higher on R².

### 5.9.4 Decision Tree

A single CART regression tree is included for interpretability rather than accuracy. It recursively splits the feature space to minimise squared error in the log target, and its fitted structure can be read directly, which makes it the one model in the study whose decision process a planner could inspect without additional tooling.

We searched maximum depth from 3 to 30 and minimum samples per leaf from 1 to 40. Its role is to establish how much of the ensembles' advantage comes from the tree structure itself and how much from averaging many of them.

**Result.** R² 0.890, MAE 414 vehicles, RMSE 959, MedAE 95, sMAPE 32.9, log-space R² 0.960. The contrast between its weak R² and its strong log-space R² shows where it fails: it handles the many small cells acceptably and misses badly on a handful of large ones, which is exactly the error pattern that averaging removes.

### 5.9.5 Random Forest

The random forest grows many trees on bootstrap samples of the training rows, restricting each split to a random subset of features, and averages their predictions. The two randomisation sources decorrelate the trees so that averaging cancels a large part of the variance a single tree suffers.

We searched the number of trees from 200 to 900 in steps of 100, the maximum depth over unlimited and 8, 12, 16 and 24, the minimum samples per leaf from 1 to 16, and the fraction of features considered at each split from 0.3 to 1.0.

**Result.** R² 0.943, MAE 270 vehicles, RMSE 690, MedAE 56, sMAPE 27.2, log-space R² 0.967. Averaging 800 trees cuts the single tree's mean absolute error by 144 vehicles, which measures the value of the ensemble alone, since both models saw the same encoding and the same rows.

### 5.9.6 Extra Trees

Extremely randomised trees follow the random forest recipe but push randomisation one step further: instead of searching for the best threshold on each candidate feature, they draw thresholds at random and keep the best of those. This lowers variance further and trains faster at the cost of higher bias on each tree.

It receives the same search space as the random forest, so the comparison between the two isolates the effect of split randomisation while the ensemble size, depth control, feature subsampling and encoding are all held identical.

**Result.** R² 0.932, MAE 301 vehicles, RMSE 754, MedAE 53, sMAPE 30.7, log-space R² 0.958. It sits just behind the random forest on five of the six metrics but ahead of it on median absolute error, so the extra randomisation helps on the typical cell and costs on the large ones.

### 5.9.7 XGBoost

XGBoost builds trees sequentially, each fitted to the gradient and curvature of the loss with respect to the current ensemble's predictions, with explicit penalties on leaf weights and a histogram-based split finder. It receives ordinal codes with the four attributes declared categorical, so splits are made on category subsets rather than on an arbitrary numeric ordering.

We searched the number of rounds from 200 to 1,200 in steps of 100, maximum depth from 3 to 12, learning rate from 0.01 to 0.3 on a log scale, row subsampling from 0.6 to 1.0, column subsampling from 0.6 to 1.0, L2 regularisation from ten to the minus three up to 20 on a log scale, and the minimum child weight from 1 to 20. The last of these matters more than usual here, because 713 of the 7,686 cells sell fewer than ten vehicles and an unconstrained tree will happily build leaves that fit them individually.

**Result.** R² 0.952, MAE 260 vehicles, RMSE 634, MedAE 75, sMAPE 29.5, log-space R² 0.964. Its selected configuration is unusually small, at 200 rounds and depth 4 with a minimum child weight of 14, which confirms that the regularising parameters rather than the capacity ones decide the outcome on a training set of this size.

### 5.9.8 LightGBM

LightGBM differs from XGBoost mainly in how it grows trees: it expands the leaf with the largest loss reduction rather than growing level by level, which produces deeper, less balanced trees for a given number of nodes and usually converges in fewer rounds. It also bundles mutually exclusive sparse features and subsamples rows by gradient magnitude. It receives the same ordinal-coded categorical view as XGBoost.

We searched the number of rounds from 200 to 1,500 in steps of 100, the number of leaves from 8 to 160, the learning rate from 0.01 to 0.3 on a log scale, the minimum samples per leaf from 5 to 60, row and column subsampling from 0.6 to 1.0, and L2 regularisation from ten to the minus three up to 20 on a log scale.

**Result.** R² 0.956, MAE 229 vehicles, RMSE 607, MedAE 56, sMAPE 26.7, log-space R² 0.968. It beats XGBoost on all six metrics while using the same encoding, so the difference is attributable to leaf-wise growth rather than to the feature treatment.

### 5.9.9 CatBoost

CatBoost is the third boosting implementation and the one whose design most directly matches this data. Its distinguishing feature is ordered target statistics: instead of encoding a category by the mean target of all rows sharing it, which leaks that row's own label, it processes rows in a random permutation and encodes each row using only the rows before it. It also grows oblivious trees, in which every node at a given depth tests the same condition, which acts as a strong regulariser and makes inference fast.

It receives ordinal codes with the four attributes passed through `cat_features`. We searched the number of iterations from 300 to 1,500 in steps of 100, depth from 4 to 10, learning rate from 0.01 to 0.3 on a log scale, and the L2 leaf regularisation from 1 to 30 on a log scale.

All four of this study's categorical features are low-cardinality attributes whose interaction with the lag features carries the fuel-transition signal, so CatBoost's encoding is applied to precisely the columns where it helps most.

**Result.** CatBoost wins the benchmark outright, taking the best value in every one of the six metrics: R² 0.984, MAE 150 vehicles, RMSE 366, MedAE 32, sMAPE 20.5, log-space R² 0.979. Its gain of 0.117 over naive persistence is 91 percent of the 0.129 that Section 5.4 shows to be available.

### 5.9.10 FT-Transformer

The FT-Transformer is the deep-tabular entry and the only attention-based model in the study. It is implemented directly rather than imported, both to avoid an extra dependency and so that every hyperparameter can be stated.

A feature tokenizer turns each of the sixteen features into a token: a numeric feature becomes its value multiplied by a learned weight plus a learned bias, and a categorical feature indexes a learned embedding table. A classification token is prepended, the sequence passes through pre-norm transformer blocks combining multi-head self-attention with a GELU feed-forward layer, and the final classification-token representation feeds a linear head. Attention therefore runs across features rather than across time.

Training uses AdamW with early stopping on the validation year at a patience of 25 epochs. We searched the token dimension over 32, 64 and 128, the number of blocks from 1 to 4, the head count over 4 and 8, dropout from 0.0 to 0.4, the learning rate from ten to the minus four up to five times ten to the minus three on a log scale, weight decay from ten to the minus six up to ten to the minus three on a log scale, and the batch size over 128, 256 and 512.

With 4,984 training rows this sits far below the scale at which attention-based tabular models overtake gradient boosting, so a mid-table finish is the expected outcome and is reported as such.

**Result.** R² 0.923, MAE 372 vehicles, RMSE 802, MedAE 91, sMAPE 40.5, log-space R² 0.943. It clears every dense one-hot model and the single tree but trails every tree ensemble, which is the placement the small-sample literature predicts.

## 5.10 The Stacking Fusion

The eleventh entry in the results table is not a new learner but a weighted blend of the ten that precede it.

Each tuned model produces a prediction vector for the validation year and another for the test year. We solve a non-negative least squares problem for the weights that best reconstruct the validation year's true counts from the ten validation vectors, subject to every weight being at least zero, and then apply those same weights unchanged to the ten test-year vectors.

The non-negativity constraint matters for two reasons. It keeps the blend interpretable as a weighted opinion rather than an arbitrary linear correction, and it stops the solver from cancelling one model against another in a way that fits the validation year and fails on the test year. Zero weights are allowed and useful, since a model whose errors are already covered by the others is simply dropped.

No hyperparameters are searched for this stage and it costs a fraction of a second, because the only data it sees are ten vectors of 1,347 numbers.

The fusion is included to answer one question: are these ten models different enough from each other that combining them beats picking the best one? Section 6.7 reports that on this data the answer is no.

**Result.** R² 0.970, MAE 189 vehicles, RMSE 501, MedAE 47, sMAPE 24.5, log-space R² 0.972. Second place. It beats nine of the ten models it is built from and loses to the tenth.

## 5.11 Hyperparameter Tuning with Optuna

Optuna handles the hyperparameter search for all ten models, using a tree-structured Parzen estimator that builds a probability model of which settings produced good scores and samples the next trial from the promising region.

Every study maximises R² on the 2024 validation year, using models fitted on 2021 to 2023. The 2025 test year is never visible to the search at any point.

**TABLE XXVII. OPTUNA SEARCH SPACES AND TRIAL BUDGETS**

| Model | Trials | Parameters searched |
|---|---|---|
| Ridge Regression | 40 | alpha, log scale from 1e-3 to 1e3 |
| k-Nearest Neighbours | 40 | k from 2 to 40; weights uniform or distance |
| Support Vector Machine | 40 | C from 0.1 to 300; gamma scale or auto; epsilon 0.01 to 0.5 |
| Decision Tree | 40 | max_depth 3 to 30; min_samples_leaf 1 to 40 |
| Random Forest | 40 | n_estimators 200 to 900; max_depth; min_samples_leaf 1 to 16; max_features 0.3 to 1.0 |
| Extra Trees | 40 | Identical space to the random forest |
| XGBoost | 40 | n_estimators 200 to 1200; max_depth 3 to 12; learning_rate; subsample; colsample_bytree; reg_lambda; min_child_weight 1 to 20 |
| LightGBM | 40 | n_estimators 200 to 1500; num_leaves 8 to 160; learning_rate; min_child_samples 5 to 60; subsample; colsample_bytree; reg_lambda |
| CatBoost | 20 | iterations 300 to 1500; depth 4 to 10; learning_rate; l2_leaf_reg 1 to 30 |
| FT-Transformer | 6 | d_token; n_blocks 1 to 4; n_heads; dropout; lr; weight_decay; batch_size |
| **Total** | **346** | |

The budgets are unequal by design. CatBoost and the FT-Transformer dominate the total cost, and giving all ten models forty trials each would have spent nearly the whole runtime inside those two. The reduced budgets are stated here rather than smoothed over, and they mean the CatBoost and FT-Transformer results should be read as lower bounds on what a larger search would find.

**TABLE XXVIII. HYPERPARAMETERS SELECTED ON THE 2024 VALIDATION YEAR**

| Model | Selected values |
|---|---|
| Ridge Regression | alpha = 52.053 |
| k-Nearest Neighbours | k = 18, weights = distance |
| Support Vector Machine | C = 3.629, gamma = scale, epsilon = 0.498 |
| Decision Tree | max_depth = 25, min_samples_leaf = 11 |
| Random Forest | n_estimators = 800, max_depth = None, min_samples_leaf = 8, max_features = 0.308 |
| Extra Trees | n_estimators = 800, max_depth = 24, min_samples_leaf = 13, max_features = 0.307 |
| XGBoost | n_estimators = 200, max_depth = 4, learning_rate = 0.0192, subsample = 0.961, colsample_bytree = 0.703, reg_lambda = 6.982, min_child_weight = 14 |
| LightGBM | n_estimators = 200, num_leaves = 43, learning_rate = 0.0176, min_child_samples = 19, subsample = 0.802, colsample_bytree = 0.847, reg_lambda = 8.857 |
| CatBoost | iterations = 1300, depth = 5, learning_rate = 0.0186, l2_leaf_reg = 1.866 |
| FT-Transformer | d_token = 64, n_blocks = 3, n_heads = 4, dropout = 0.023, lr = 0.00296, weight_decay = 6.36e-5, batch_size = 512 |

Two patterns in Table XXVIII are worth noting. Both boosting models that use a round count chose the smallest value in their range, 200, paired with a low learning rate and heavy regularisation. On 4,984 training rows the regularising parameters decide the outcome and the capacity parameters barely matter. And both bagged ensembles independently chose almost the same feature fraction, 0.308 and 0.307, from a continuous range between 0.3 and 1.0, which suggests the lower bound of that range was the binding constraint and a wider search might have gone lower still.

**TABLE XXIX. TUNING COST BY MODEL**

| Model | Trials | Tuning seconds | Seconds per trial |
|---|---|---|---|
| Ridge Regression | 40 | 0.2 | 0.005 |
| k-Nearest Neighbours | 40 | 1.5 | 0.038 |
| Decision Tree | 40 | 1.1 | 0.028 |
| LightGBM | 40 | 34.8 | 0.87 |
| Support Vector Machine | 40 | 41.4 | 1.04 |
| Extra Trees | 40 | 44.4 | 1.11 |
| XGBoost | 40 | 56.8 | 1.42 |
| Random Forest | 40 | 162.1 | 4.05 |
| CatBoost | 20 | 544.5 | 27.23 |
| FT-Transformer | 6 | 1,375.5 | 229.25 |
| **Total** | **346** | **2,262.3** | |

The cost spread across Table XXIX is extreme. A ridge trial costs 0.005 seconds and an FT-Transformer trial costs 229.25, a ratio of about 46,000 to one. The transformer received six trials and still consumed 61 percent of the entire tuning budget. This is the measurement that justifies the unequal budgets in Table XXVII, and it is worth stating in numbers rather than asserting as a general expectation.

## 5.12 Evaluation Metrics

Six error metrics are computed for every entry. They are described below in the order they appear in the results table, and Section 6.5 shows that they rank the models differently, which is one of the findings of the project rather than a nuisance.

### 5.12.1 Coefficient of Determination

R² is the primary metric, reported on the test year in real units as one minus the ratio of residual sum of squares to total sum of squares. It is primary for two reasons specific to this study. The project's whole argument is about how much variance a model explains relative to a training-free baseline, and R² expresses exactly that comparison on a fixed scale. And R² is directly comparable across the four split protocols in Section 5.6, which is what makes the contrast between 0.9884 and 0.8668 legible.

A value of zero corresponds to predicting the training mean everywhere. Negative values are possible and do occur: an untuned ridge regression on this skewed target scores below zero, because a linear fit on raw counts is worse than simply guessing the average.

### 5.12.2 Mean Absolute Error

MAE is the average absolute difference between predicted and actual units, in vehicles. It treats every configuration cell equally regardless of size, which is the right weighting when the question is how wrong a typical planning number is.

It is also the metric with the most direct operational meaning here. An MAE of 400 says the average configuration's build plan would be off by roughly four hundred cars. Because the cell sizes span four orders of magnitude, MAE and R² can rank models differently, and Section 6.3 shows them doing exactly that.

### 5.12.3 Root Mean Squared Error

RMSE squares the errors before averaging, so it penalises large misses far more heavily than small ones and is dominated by the biggest configuration cells.

It is reported alongside MAE precisely because of that difference. The ratio between the two indicates how concentrated a model's error is. A model with a low MAE and a high RMSE is accurate on most cells and badly wrong on a few large ones, which is a meaningfully different failure from being uniformly mediocre.

### 5.12.4 Median Absolute Error

MedAE is the median of the absolute errors and therefore ignores the tail entirely. With 713 cells selling fewer than ten vehicles and a handful selling tens of thousands, the mean-based metrics are pulled around by the large cells, and MedAE answers the complementary question of what the error looks like for an ordinary cell. Comparing MedAE with MAE gives a direct read on skew in the error distribution.

### 5.12.5 Symmetric Mean Absolute Percentage Error

sMAPE expresses the error as a percentage of the average of the actual and predicted values, averaged across cells.

We report it instead of plain MAPE because some cells sell single-digit numbers of vehicles, and MAPE divides by the actual value, so a cell selling one car and predicted at three contributes 200 percent and a cell selling zero is undefined. sMAPE bounds each cell's contribution and remains defined throughout, which makes it usable on this target where MAPE is not.

### 5.12.6 R² in Log Space

Since every model is fitted on `log1p(units)`, we also report R² computed between the log of the actual and the log of the predicted counts. This is the space in which the loss was actually minimised, so it measures how well the optimisation succeeded on its own terms, and it weights all cells roughly equally rather than in proportion to their size.

A model that scores well in log space but poorly in real units is fitting the many small cells at the expense of the few large ones, and the pair of numbers exposes that trade-off directly. Section 6.5 shows the single decision tree doing exactly this.

### 5.12.7 Paired Wilcoxon Signed-Rank Test

To decide whether a difference between two models is real, the Wilcoxon signed-rank test is applied to their per-cell absolute errors. The test is paired because every model is scored on exactly the same 1,343 configurations, so comparing errors cell by cell is far more sensitive than comparing two summary numbers. It is non-parametric because the errors are strongly right-skewed and the normality assumption behind a paired t-test does not hold.

### 5.12.8 Holm-Bonferroni Correction

Comparing the best model against ten competitors at the five percent level would produce at least one false positive roughly forty percent of the time. Holm's step-down procedure corrects for this by sorting p-values ascending and comparing each against a progressively less severe threshold.

Both procedures are specified here because they are the ones that should be applied. Section 6.10 records honestly that the single-year test set of this run did not permit them, so the adjacent ranks in Table XXXI are reported as measured rather than as tested.

## 5.13 Training-Free Baselines

Four baselines that require no fitting whatsoever are carried through the same evaluation code as the models.

The **train mean** predicts the average of the training targets for every cell. It defines what an R² of zero means and it lands at −0.0087 on the test year, marginally below zero because the test year's mean differs slightly from the training years'.

The **product of marginals** predicts each cell's count from the independent shares of its four attributes multiplied together and scaled to the year total. It scores 0.0823. This is a useful control because it tests whether the attributes interact at all: if the file were perfectly independent, this baseline would do well, and it does not.

**Naive persistence** predicts that each configuration sells exactly what it sold last year. It requires no training and it reaches 0.8668 with a mean absolute error of 434.5 vehicles. This is the reference that a planner actually has available, and it is the number every model in Chapter 6 must be read against.

The **oracle baselines** are given true information about the test year and exist to measure how much that information is worth. Persistence rescaled by the true 2025 grand total reaches 0.8873. Persistence rescaled by the four true per-fuel growth factors reaches 0.9957. Section 6.4 uses the gap between those two to decompose what the task contains.

## 5.14 Software Structure of the Project

The project is organised as one notebook supported by a configuration block, with every path, seed and setting defined once so that nothing can drift out of step.

```
Car Sales/
├── Car_Sales_Research.ipynb        the main notebook
├── mercedes_benz_sales_2020_2025.csv   the 570 MB source file
├── prompt.txt                      the working plan
├── paper_figures/                  fifteen figures at 300 dpi
└── results/
    ├── cache/                      profile, aggregated configurations, best parameters
    ├── figures/                    working copies
    └── excel/
        ├── 01_data_profile.xlsx
        ├── 02_structural_audit.xlsx
        ├── 03_degenerate_tasks.xlsx
        ├── 04_eda_tables.xlsx
        ├── 05_aggregated_target.xlsx
        ├── 06_splits_baselines.xlsx
        ├── 07_feature_matrix.xlsx
        ├── 08_regression_untuned.xlsx
        ├── 09_tuning.xlsx
        └── 10_regression_results.xlsx
```

Ten Excel workbooks are written, one per stage of the pipeline. `01_data_profile` holds the overview, the categorical and numeric summaries and the marginal distribution of every column. `02_structural_audit` holds the zero-variance check, the price and horsepower distributions by model, the eta squared measurements, the within-model correlations and the confounding summary. `03_degenerate_tasks` holds the verdict on each rejected framing. `04_eda_tables` holds the tier assignment, the pooled and within-tier correlation matrices and the yearly totals. `05_aggregated_target` holds all 7,686 configuration cells, the target summary and the demand tiers. `06_splits_baselines` holds the four split protocols and the four baselines. `07_feature_matrix` holds the feature list, the split sizes, the imputation medians and the leakage audit. `08_regression_untuned` holds the default-settings pass. `09_tuning` holds every model's selected parameters, trial count and search time. `10_regression_results` holds the final scored table.

Writing every intermediate result to a workbook was deliberate rather than convenient. It means every number in Chapter 6 can be traced back to the cell that produced it, and it means the tables in this report were copied from generated output rather than typed by hand.

Two properties of the pipeline are worth stating explicitly. A single random seed of 42 is applied to every scikit-learn estimator, to all three boosting libraries, to the Optuna sampler and to the PyTorch initialisation and data shuffling. And the test year is touched exactly once, at the point where each tuned model is scored, with feature construction, the marginal shares, the imputation medians and the standardiser all derived from data strictly earlier than it.

---

\newpage
# Chapter 6
# Results and Discussion

## 6.1 The Baselines

Every number in this chapter should be read against methods that cost nothing to compute, and all four were run through the identical evaluation code as the eleven fitted entries.

**TABLE XXX. TRAINING-FREE BASELINES ON THE TEMPORAL PROTOCOL**

| Baseline | R² | MAE (vehicles) | What it assumes |
|---|---|---|---|
| Train mean | −0.0087 | 1,833.2 | Every configuration sells the average amount |
| Product of marginals | 0.0823 | 1,231.0 | The four attributes are independent |
| **Naive persistence** | **0.8668** | **434.5** | **Next year looks like last year** |
| Persistence, oracle year total | 0.8873 | 426.8 | Next year looks like last year, scaled to a known total |
| Persistence, oracle per-fuel factors | 0.9957 | 78.8 | Next year looks like last year, scaled by four known factors |

Three things follow from this table.

The train mean lands at −0.0087, which is marginally below zero because the test year's mean differs slightly from the training years'. It confirms that the evaluation code is doing what it should: an R² of zero corresponds exactly to predicting the average everywhere.

The product of marginals scores 0.0823. This baseline predicts each cell from the independent shares of its four attributes multiplied together, so it would perform well if the file were perfectly independent. It does not, which confirms that the attributes do interact enough to matter, even though Section 5.3.4 showed those interactions to be individually weak.

Naive persistence is the important one. It copies each configuration's 2024 count straight into 2025, requires no fitting whatsoever, and reaches an R² of 0.8668 with a mean absolute error of 434.5 vehicles. That is the reference a planner actually has available, and it means the interesting range of this problem is not from zero to one. It runs from 0.8668 upward, and Section 6.4 shows that it does not run very far.

## 6.2 Main Model Comparison

Table XXXI is the main result of the study. Every model was refitted with its selected hyperparameters on the years 2021 to 2024 and scored once on 2025, and the two training-free baselines are placed in the same table so that the comparison cannot be lost in the surrounding text.

**TABLE XXXI. REGRESSION RESULTS ON THE HELD-OUT TEST YEAR 2025, 1,343 CONFIGURATION CELLS**

| Rank | Model | R² | MAE | RMSE | MedAE | sMAPE | R² log | Gain over persistence |
|---|---|---|---|---|---|---|---|---|
| 1 | **CatBoost** | **0.984** | **150** | **366** | **32** | **20.5** | **0.979** | **+0.117** |
| 2 | Stacking fusion | 0.970 | 189 | 501 | 47 | 24.5 | 0.972 | +0.103 |
| 3 | LightGBM | 0.956 | 229 | 607 | 56 | 26.7 | 0.968 | +0.089 |
| 4 | XGBoost | 0.952 | 260 | 634 | 75 | 29.5 | 0.964 | +0.085 |
| 5 | Random Forest | 0.943 | 270 | 690 | 56 | 27.2 | 0.967 | +0.076 |
| 6 | Extra Trees | 0.932 | 301 | 754 | 53 | 30.7 | 0.958 | +0.065 |
| 7 | FT-Transformer | 0.923 | 372 | 802 | 91 | 40.5 | 0.943 | +0.056 |
| 8 | Support Vector Machine | 0.898 | 342 | 924 | 95 | 46.5 | 0.922 | +0.031 |
| 9 | Ridge Regression | 0.895 | 534 | 937 | 177 | 62.8 | 0.868 | +0.028 |
| 10 | Decision Tree | 0.890 | 414 | 959 | 95 | 32.9 | 0.960 | +0.023 |
| 11 | k-Nearest Neighbours | 0.878 | 444 | 1010 | 122 | 47.6 | 0.922 | +0.011 |
| - | *Naive persistence* | *0.8668* | *434.4* | *1055.5* | *88.0* | *35.57* | *0.9555* | *-* |
| - | *Train mean* | *−0.0087* | *1833.2* | *2904.4* | *1516.7* | *127.76* | *−0.7512* | *-* |

Bold marks the best value in each column. Italic rows are training-free baselines, shown for reference rather than ranked.

CatBoost finishes first at R² 0.984, with a mean absolute error of 150 vehicles per configuration and a root mean squared error of 366. It is the only entry that takes the best value in every one of the six metrics, which is why it is reported as the winner without qualification. The stacking fusion is second at 0.970, LightGBM third at 0.956 and XGBoost fourth at 0.952.

The gradient boosting family occupies three of the top four places and the fourth is a blend of all ten models. Below them come the two bagged ensembles, then the FT-Transformer, and the three dense one-hot models and the single tree fill the bottom. That ordering is close to what the tabular literature predicts, and the FT-Transformer's seventh place at 4,984 training rows is the placement the small-sample studies reviewed in Section 3.4 would lead a reader to expect.

Every one of the eleven fitted entries clears naive persistence at 0.8668. Read on its own, that sounds like eleven successes. Section 6.3 shows that it is not.

![Figure 21](paper_figures/Fig12_Leaderboard.png)

**Figure 21.** Regression leaderboard on the held-out year. The dashed line is naive persistence and the dotted line is persistence rescaled by the four true per-fuel growth factors, which marks how much signal the task actually contains. Every fitted entry sits between the two, and CatBoost sits closest to the oracle.

## 6.3 Where R² and Mean Absolute Error Disagree

The spread inside Table XXXI is narrower than the spread between the families that produced it, and that is the first thing worth reading from it. Eleven entries cover 0.106 in R², from 0.878 to 0.984, while the same eleven cover a factor of three in mean absolute error, from 150 vehicles to 534.

R² compresses what MAE keeps visible. R² is scored against the variance of a target whose largest cells are two orders of magnitude bigger than its smallest, so a model can look close to the leader on R² while being three times worse on the number a planner would actually use.

**TABLE XXXII. GAIN OVER PERSISTENCE IN R² AND IN VEHICLES**

| Model | R² gain | MAE (vehicles) | Vehicles saved per cell | Error reduction |
|---|---|---|---|---|
| CatBoost | +0.117 | 150 | 284.4 | 65.5% |
| Stacking fusion | +0.103 | 189 | 245.4 | 56.5% |
| LightGBM | +0.089 | 229 | 205.4 | 47.3% |
| XGBoost | +0.085 | 260 | 174.4 | 40.1% |
| Random Forest | +0.076 | 270 | 164.4 | 37.8% |
| Extra Trees | +0.065 | 301 | 133.4 | 30.7% |
| Support Vector Machine | +0.031 | 342 | 92.4 | 21.3% |
| FT-Transformer | +0.056 | 372 | 62.4 | 14.4% |
| Decision Tree | +0.023 | 414 | 20.4 | 4.7% |
| k-Nearest Neighbours | +0.011 | 444 | **−9.6** | **−2.2%** |
| Ridge Regression | +0.028 | 534 | **−99.6** | **−22.9%** |

Table XXXII is where the study earns its baseline discipline. Reading the R² gain column alone, every entry improves on persistence and the story is eleven successes of varying size. Reading the vehicles column, two entries make the average configuration's build plan worse than simply copying last year's number.

Ridge regression is the starker of the two. It scores an R² of 0.895, which is ninth of eleven and sounds respectable, and its mean absolute error of 534 vehicles is 99.6 vehicles worse than doing nothing at all. A linear model can place the large configurations roughly correctly and thereby collect most of the available variance, while being wrong about almost every individual cell. It is last in the table on mean absolute error, median absolute error, sMAPE and log-space R² simultaneously.

k-nearest neighbours is the other. It adds 0.011 in R² and its mean absolute error of 444 vehicles is 9.6 worse than persistence's 434.4. On the metric a planner would use, it does not improve on copying last year's count at all.

At the top of the table the improvement is real. Persistence misses by 434 vehicles per configuration on average and CatBoost by 150, which is a reduction of 65.5 percent. For a plant planning build volumes, that is the difference between a plan that is routinely wrong by a few hundred cars per configuration and one that is usually wrong by rather fewer.

Section 5.4 explains why the margins compress at the bottom. The only attribute whose mix moves across the six years is fuel type, so everything a model can add to persistence is an estimate of four growth factors, and everything else in the file is stationary noise that persistence already captures for free. A model that fails to pick up the fuel transition has nothing else to contribute.

## 6.4 How Much Signal the Task Contains

The most useful measurement in this project for interpreting Table XXXI is not in Table XXXI at all. It is the decomposition of what the forecasting task actually contains, and it converts an abstract question into a concrete one.

**TABLE XXXIII. HEADROOM DECOMPOSITION IN FOUR REFERENCES**

| Reference | R² | Gain over persistence | What it represents |
|---|---|---|---|
| Naive persistence | 0.8668 | - | The free baseline |
| Persistence, true year total known | 0.8873 | +0.0206 | Value of knowing the market size |
| **CatBoost, the best fitted model** | **0.984** | **+0.1172** | **What the benchmark achieved** |
| Persistence, four true fuel factors known | 0.9957 | +0.1289 | Value of knowing the fuel transition |

Read the second and fourth rows together. Handing persistence the true 2025 grand total, which is a genuinely useful piece of information a market analyst might supply, lifts R² by only 0.0206. Handing it instead the four true per-fuel growth factors lifts it by 0.1289, which is more than six times as much, and takes mean absolute error from 434.5 vehicles down to 78.8.

The year level is almost worthless and the fuel mix is almost everything. That is the whole task in one comparison.

Now place CatBoost between them. It gains 0.1172 of the 0.1289 that was available, which is 90.9 percent of the headroom. The remaining 9.1 percent is the gap between a very good estimate of four growth factors and the true ones, and nobody in this benchmark reached it.

This locates the benchmark precisely and answers a question a reader would otherwise be unable to answer. Is an R² of 0.984 good? On its own the number carries no information. Against a free baseline of 0.8668 and a ceiling of 0.9957, it means the winning model captured just over nine tenths of everything that was there to capture, and the models below it captured proportionally less of the same four numbers.

It also reframes what every entry in Table XXXI is doing. None of them is learning anything about cars. All of them are estimating, with varying success, how fast petrol and diesel are falling and how fast hybrid and electric are rising, and applying that estimate to a persistence forecast that was already 87 percent correct.

![Figure 22](paper_figures/Fig13_Headroom.png)

**Figure 22.** What the task contains, in four references. Knowing the true 2025 total is worth 0.0206 over persistence; knowing the four true per-fuel growth factors is worth 0.1289. CatBoost adds 0.1172 of that 0.1289.

## 6.5 The Six Metrics Rank the Table Differently

The six metrics do not agree on an ordering below the top two entries, and the disagreements are informative rather than a nuisance.

**TABLE XXXIV. RANK OF EACH ENTRY UNDER EACH OF THE SIX METRICS**

| Entry | R² | MAE | RMSE | MedAE | sMAPE | R² log |
|---|---|---|---|---|---|---|
| CatBoost | 1 | 1 | 1 | 1 | 1 | 1 |
| Stacking fusion | 2 | 2 | 2 | 2 | 2 | 2 |
| LightGBM | 3 | 3 | 3 | 4= | 3 | 3 |
| XGBoost | 4 | 4 | 4 | 6 | 5 | 5 |
| Random Forest | 5 | 5 | 5 | 4= | 4 | 4 |
| Extra Trees | 6 | 6 | 6 | **3** | 6 | 7 |
| FT-Transformer | 7 | 8 | 7 | 8 | 9 | 9 |
| Support Vector Machine | 8 | 7 | 8 | 9= | 10 | 10= |
| Ridge Regression | 9 | **12** | 9 | **12** | **12** | **12** |
| Decision Tree | 10 | 9 | 10 | 9= | **7** | **6** |
| k-Nearest Neighbours | 11 | 11 | 11 | 11 | 11 | 10= |
| *Naive persistence* | *12* | *10* | *12* | ***7*** | *8* | *8* |

Bold marks the placements that differ most sharply from an entry's R² rank.

CatBoost and the fusion take first and second under every metric, which is why the top of the leaderboard is not in dispute. Below them the orderings come apart, and four cases are worth reading closely.

**The decision tree is tenth on R² but sixth on log-space R² and seventh on sMAPE.** Both of those metrics weight every cell equally. The tree is competent on the many small configurations and loses its position on the few large ones that dominate a squared-error metric. Its error is concentrated rather than uniform.

**Ridge regression is the mirror image.** It is ninth on R² and last of all twelve entries on mean absolute error, median absolute error, sMAPE and log-space R² at the same time. A linear model on this target collects variance from the large cells and gets nearly every individual cell wrong.

**Extra trees ranks sixth on R² but third on median absolute error** at 53 vehicles, ahead of both LightGBM and the random forest at 56. The extra split randomisation helps on the typical cell and costs on the large ones, which is exactly the trade-off Section 2.2.9 predicted.

**Naive persistence is last of all twelve entries on R² and seventh on median absolute error**, ahead of the FT-Transformer, the support vector machine, the decision tree, k-nearest neighbours and ridge regression. This is the most striking single row in the table. The typical configuration is handled about as well by copying last year's number as by most of the fitted models, and the models that beat persistence earn their advantage on the large cells where the petrol and diesel volumes are collapsing.

The practical conclusion is that outside the top two, which model is better depends on which error a reader is paying for. A planner who cares about the total volume misallocated across the range should read RMSE. A planner who cares about how wrong a typical build plan is should read median absolute error, and under that metric the ordering changes substantially.

![Figure 24](paper_figures/Fig15_Metric_Ranks.png)

**Figure 24.** Rank of each entry under each of the six metrics, with the naive persistence baseline included among the twelve. Lines that cross are entries whose relative quality depends on which error the reader cares about.

---
## 6.6 Computational Cost

Computational cost and accuracy are only loosely related here, and Table XXXV shows the relationship at a glance. Fit times are the final refit on 2021 to 2024, measured on the reference CPU configuration described in Section 4.4.

**TABLE XXXV. FIT TIME AGAINST TEST-YEAR ACCURACY**

| Model | Final fit (s) | Tuning (s) | Total (s) | R² | R² per second of fitting |
|---|---|---|---|---|---|
| Ridge Regression | 0.03 | 0.2 | 0.23 | 0.895 | 29.83 |
| k-Nearest Neighbours | 0.13 | 1.5 | 1.63 | 0.878 | 6.75 |
| Decision Tree | 0.14 | 1.1 | 1.24 | 0.890 | 6.36 |
| LightGBM | 1.99 | 34.8 | 36.79 | 0.956 | 0.48 |
| Support Vector Machine | 2.12 | 41.4 | 43.52 | 0.898 | 0.42 |
| XGBoost | 2.49 | 56.8 | 59.29 | 0.952 | 0.38 |
| Extra Trees | 4.73 | 44.4 | 49.13 | 0.932 | 0.20 |
| Random Forest | 6.68 | 162.1 | 168.78 | 0.943 | 0.14 |
| CatBoost | 104.54 | 544.5 | 649.04 | **0.984** | 0.009 |
| FT-Transformer | 1,007.30 | 1,375.5 | 2,382.80 | 0.923 | 0.001 |
| *Naive persistence* | *0* | *0* | *0* | *0.8668* | *undefined* |

Four readings come out of this table.

**Third and fourth place cost about two seconds each.** LightGBM reaches 0.956 in 1.99 seconds and XGBoost 0.952 in 2.49. For any application where the model is refitted often, these are the entries that matter.

**CatBoost buys the extra 0.028 over LightGBM for 104.5 seconds.** That is a fifty-fold increase in training time for a gain that is real but modest. Whether the trade is worth making depends on how often the model is refitted and how much a hundred vehicles of error costs, neither of which is a machine learning question. For a planning cycle that runs once a quarter, 104 seconds is nothing and the accuracy is worth having. For a system refitted nightly on incoming data, LightGBM is the more sensible choice.

**The FT-Transformer is the outlier in the wrong direction.** It took 1,007.3 seconds to fit, ten times CatBoost's cost, for an R² of 0.923 and seventh place. Including its tuning, it consumed 2,382.8 seconds, which is more than half the total compute of the entire study, for an entry that finishes below every tree ensemble. This is the expected ordering for tabular data at this scale and it was predicted in advance in Section 3.4, but it is worth stating in numbers rather than citing as a general expectation.

**The cheapest entry is closer to the top than its cost suggests.** A single decision tree reaches 0.890 in 0.14 seconds, which is within 0.094 of the best model in the study for roughly one seven-thousandth of the training cost. Anyone assuming that a large model is required for this problem should look at that row first.

The last column, R² per second, is included as a blunt efficiency measure and it inverts the leaderboard almost completely. It should not be read as a ranking, since an R² of zero is already available for free and the column therefore rewards models that add very little very quickly. It is included because the ratio between the top and bottom of it is roughly thirty thousand to one, which is a larger spread than anything else in this report.

![Figure 23](paper_figures/Fig14_Cost_Vs_Accuracy.png)

**Figure 23.** Final fit time against test-year R², with time on a logarithmic axis. The two-second boosting models sit close to the top; the thousand-second transformer does not.

## 6.7 Why the Stacking Fusion Did Not Win

The stacking fusion finished second rather than first, at 0.970 against CatBoost's 0.984, and the negative result is worth stating plainly rather than tucking away.

Non-negative least squares weights were fitted on the 2024 validation year and applied unchanged to 2025. The method was given every opportunity to work: it had all ten prediction vectors available, the weights were free to concentrate entirely on one model if that had been best, and the constraint that weights be non-negative prevented the kind of aggressive cancellation that fits a validation year and fails afterwards.

An ensemble beats its best member only when the members make different mistakes. Here they do not. The four boosting and bagging entries share an encoding, a target transform and a feature set, and they agree closely enough that averaging them pulls the blend towards the middle of the group rather than past its leader. Section 6.4 explains why the agreement is so tight: every model is estimating the same four fuel growth factors, so their predictions are highly correlated by construction rather than by coincidence.

It is worth being fair to the fusion about what it did achieve. It beat nine of the ten models it was built from, and it would have been the better choice for anyone who had to commit to a method before seeing the test year. That is the property stacking is actually for: it is safer than picking a model in advance, not necessarily better than the best model chosen with hindsight. On a benchmark where the winner is known afterwards, that safety looks like a loss. In a deployment where next year's winner is unknown, it looks like the sensible option.

The conclusion for future work is specific rather than general. The problem is not that stacking does not work; it is that these ten candidates are too similar. An ensemble built for diversity, pairing a boosting model with a genuine time-series forecaster and a share model, which fail in different places, is far more likely to beat CatBoost than another blend of tree-based learners.

## 6.8 The Split Protocol as a Result

The single finding this project would most want carried forward is that the audit changed the answer more than any model did, and the split protocol is the clearest example.

The spread across eleven tuned entries on the honest protocol is 0.106 in R², from 0.878 to 0.984. The spread produced by changing nothing but the split protocol, with one fixed model, is 0.2795, from 0.9884 under a random split to 0.7089 under the temporal one. The protocol effect is nearly three times the model effect.

Put differently, a study on this file could have reported almost any headline it wanted by choosing a protocol, and the choice would not have been visible to a reader looking at the final table. A random split with a strong booster gives 0.9884. That is a better-looking number than anything in Table XXXI, it requires no audit, no leakage repair and no baseline discipline, and it is entirely meaningless because each of the 1,360 configurations recurs in nearly every year, so the model is recalling a level rather than forecasting one.

The same applies to the target. Three of the four obvious framings in this file are degenerate, and each of them can be made to produce a plausible-looking number. Price prediction at an R² of 0.7705 would have passed without comment in most reports, and only the eta squared measurement of 0.7648 reveals it as a lookup table.

Reporting the checks alongside the benchmark is therefore not extra caution. On this dataset it is the difference between a result and an artefact.

## 6.9 Discussion

### 6.9.1 What a Baseline Is For

The forecasting literature has argued for decades that accuracy is only interpretable relative to a naive method, and this study is an unusually clean illustration of why.

An R² of 0.878 sounds respectable for a demand forecast and would pass without comment in most tables. Placed next to persistence at 0.8668 it is revealed as an improvement of 0.011. Placed next to that model's mean absolute error of 444 vehicles against persistence's 434 it is revealed as no improvement at all. The absolute value of R² does not carry the information a reader needs; the position relative to the free baseline does, and the two can disagree.

We would go further and argue that the fuel-factor oracle at 0.9957 is the more useful second reference, because it converts an abstract question into a concrete one. Asking whether 0.984 is a good score has no answer. Asking what fraction of the available headroom a model captured has the answer 90.9 percent, and that number means something to a reader who has never seen this dataset.

### 6.9.2 Which Model a Practitioner Should Reach For

CatBoost wins here and Section 5.9.9 gives the mechanism. Ordered target statistics are applied to exactly the four low-cardinality attributes whose interaction with the lag features carries the fuel-transition signal, which is the regime the encoding was designed for. That is a reason rather than a coincidence, and it suggests the result would repeat on similarly shaped data.

But the margin over LightGBM is 0.028 in R² for a fifty-fold increase in fit time, and the margin over a single decision tree is 0.094 for a seven-thousand-fold increase. What the benchmark can say with confidence is that the gradient boosting family occupies the top four places, that the attention-based model does not reach them at this sample size, and that the cheapest entry in the study is within a tenth of the most expensive one.

**TABLE XXXVI. DEPLOYMENT RECOMMENDATION BY SCENARIO**

| Scenario | Recommended entry | Reason |
|---|---|---|
| Maximum accuracy, refit each planning cycle | CatBoost | Best on all six metrics; 104 s is nothing quarterly |
| Refit nightly on incoming data | LightGBM | 0.956 in 1.99 seconds, third overall |
| Planner needs to inspect the logic | Decision Tree | The only readable model; 0.890 for 0.14 seconds |
| Must commit before seeing next year | Stacking fusion | Beats nine of ten members; safer than choosing in advance |
| Typical configuration matters most | Extra Trees | Third on median absolute error at 53 vehicles |
| No modelling capability at all | Naive persistence | 0.8668 for free; beats two fitted models on MAE |
| Not recommended here | Ridge, k-NN | Both have MAE worse than doing nothing |
| Not recommended at this scale | FT-Transformer | 2,383 s of compute for seventh place |

The last two rows are the ones worth carrying away. Two of the ten models tested would look acceptable on an R²-only report and make the average build plan worse than copying last year's number.

### 6.9.3 Comparison With Earlier Work

The studies reviewed in Section 3.2 report figures such as an R² of 0.9373 for XGBoost on car resale value and 96.52 percent for a LightGBM and XGBoost combination on used car prices. Our 0.984 is higher than both, and that comparison means nothing on its own.

The datasets, the targets and the difficulty are all different, and none of those studies states what a trivial method would have scored. A model reaching 0.9373 on data where persistence reaches 0.20 has done far more work than a model reaching 0.984 on data where persistence reaches 0.8668. Our own headroom decomposition makes the point about our own result: the winning model added 0.117 to a free baseline that was already at 0.8668, and describing that as "an R² of 0.984" without the baseline attached overstates it considerably.

This is a general point about how to read applied machine learning results rather than a criticism of those papers.

## 6.10 Limitations

Six limitations should temper how far these results are read.

**The dataset is synthetic and our own audit is the evidence.** Prices are uniform draws inside model-keyed bands, colour and fuel are independent of every other attribute to within a Cramér's V of 0.001, only the fuel mix drifts over time, and there is not a single missing cell in 12.1 million rows. Real vehicle demand has promotions, supply constraints, competitor launches, regional variation and price elasticity, none of which exist in this file. The ranking of the ten models here should not be transferred to a real planning system. What does transfer is the methodology: the audit sequence, the split comparison, the leakage test and the baseline discipline are all dataset-independent, and the failure modes they exposed can appear in any aggregate-then-forecast pipeline.

**The test set is a single year scored once.** We designed it that way to avoid selecting on the test year, but it means the leaderboard rests on one temporal transition. The paired significance tests specified in Section 5.12 were not run, because a single transition does not provide the repeated comparisons they need. The small gaps between adjacent ranks, such as the 0.004 between LightGBM and XGBoost, should therefore be read as provisional rather than established. The gap between CatBoost and the rest is large enough that we do not expect it to be a sampling artefact, but we did not verify it across seeds, and a single-seed margin is weaker evidence than a tested one.

**The search budgets were unequal.** CatBoost received 20 trials and the FT-Transformer 6, against 40 for the other eight models, because both dominate the total cost. Both results should therefore be read as lower bounds on what a fuller search would find. This cuts against the winner as well as the loser: CatBoost may be better than 0.984 with a larger budget.

**`Year` is excluded from the feature set.** Tree models cannot extrapolate outside their training range, so a raw year index would have been actively harmful. The consequence is that no model in this study can express a trend directly, and all of them must infer the fuel drift through the lag features instead. A model class that can extrapolate, such as a linear trend fitted per fuel type, is not represented in the benchmark at all and Section 7.2 proposes adding one.

**The fusion weights were fitted on a single validation year.** The ensemble's second-place finish reflects the model agreement observed on the 2023 to 2024 transition and might differ on another.

**The leaderboard depends on the encoding as well as the model.** Each family received the representation it needs, which was the fairer of the two available choices, but it means Table XXXI measures model plus encoding rather than model alone. The three dense one-hot entries in particular are handicapped by an encoding that spreads thirty-three binary columns across a distance or a coefficient vector, and their placement should be read with that in mind.

---

\newpage
# Chapter 7
# Conclusion and Future Work

## 7.1 Conclusion

This project audited a 12,132,666-row vehicle sales file before modelling it, and the audit changed the study more than any modelling decision did.

Three of the file's four obvious prediction targets turned out to be degenerate. `Sales Volume` is a constant at 1 with zero variance, so it cannot be regressed. `Base Price` can be predicted to an R² of 0.7705, but the car model name alone explains 0.7648 of price variance, so a gradient booster with access to every column recovers a seventeen-entry lookup table and adds 0.0057, and the residual it competes for is uniform noise that is unlearnable by construction. `Fuel Type` is independent of every other column within any given year, with a maximum Cramér's V of 0.0018 across eighteen tests, against 0.0600 for the one genuine interaction in the file. A fourth finding explains why the file looks richer than it is: horsepower and price correlate at 0.4425 pooled and at 0.0001 within car model, which is Simpson's paradox produced entirely by three price bands.

Aggregating to 7,686 configuration cells produces a well-posed demand target, but only under a temporal split. A random split scores 0.9884 and a group holdout 0.9859, and both measure recall rather than forecasting, because every configuration recurs in nearly every year. A sampling-precision leak was also found and removed, in which each cell's mean price and mean horsepower encode the cell's own size through a one-over-root-n signature, measured at a correlation of −0.4825 for horsepower against a theoretical −0.5 and worth 0.0037 in R².

On the corrected features and the honest protocol, CatBoost leads at R² 0.984 with a mean absolute error of 150 vehicles, taking the best value in all six metrics. The stacking fusion is second at 0.970 and LightGBM third at 0.956. Every fitted entry clears naive persistence at 0.8668, but the margins are not uniform: the top three cut the error by half or better, while k-nearest neighbours adds 0.011 in R² and no improvement at all in mean absolute error, and ridge regression is 99.6 vehicles per cell worse than doing nothing.

**TABLE XXXVII. OBJECTIVES SET AGAINST OUTCOMES ACHIEVED**

| Objective | Outcome |
|---|---|
| 1. Profile all 12.1 million rows completely | Done. Tables I to V; two constant columns found, zero missing cells |
| 2. Test each candidate target against a trivial reference | Done. Table XII; all three obvious framings rejected with a measured reason |
| 3. Measure correlations pooled and within groups | Done. Tables VII to X; the price-horsepower cell falls from 0.443 to 0.000 |
| 4. Construct a well-posed target by verified aggregation | Done. 7,686 cells from 1,360 configurations; counts sum exactly to 12,132,666 |
| 5. Compare split protocols under one fixed model | Done. Table XIX; the protocol moves R² by 0.2795, nearly three times the model spread |
| 6. Audit engineered features for leakage and repair | Done. Tables XXIII and XXIV; channel measured at −0.4825 against a theoretical −0.5 |
| 7. Benchmark ten models plus a fusion, tuned identically | Done. Table XXXI; 346 Optuna trials, each model scored once on a frozen test year |
| 8. Report six metrics with baselines and quantify the headroom | Done. Tables XXX to XXXIV; the winner captured 90.9% of the available signal |

Beyond the leaderboard, the work makes four points that generalise past this dataset.

**The audit changes the answer more than the model does.** The spread across eleven tuned entries on the honest protocol is 0.106 in R². The spread produced by changing nothing but the split protocol, with one fixed model, is 0.2795. A study on this file could have reported almost any headline it wanted by choosing a protocol, and the choice would not have been visible to a reader looking at the final table.

**A target should be tested before it is predicted.** Three of the four framings here produce plausible-looking numbers and mean nothing. The price framing in particular would have yielded "an R² of 0.77 on vehicle price prediction" with no sign to a reader that the figure is a lookup table. Rejecting it required one eta squared measurement.

**A per-group summary statistic can encode the group size.** Any pipeline that aggregates transactions into cells and then feeds a per-cell mean back as a feature for predicting that cell's size is exposed to this channel. It is small here at 0.0037 in R², because the underlying bands are wide, but its size depends on how tight the source distribution is rather than on anything the analyst controls.

**An accuracy figure needs both a floor and a ceiling.** Naive persistence at 0.8668 supplies the floor, and the per-fuel oracle at 0.9957 supplies the ceiling. Between them they convert the uninterpretable statement "R² of 0.984" into the interpretable one "captured 90.9 percent of the available headroom", and they reveal that two of the eleven fitted entries make the average build plan worse than copying last year's number.

## 7.2 Future Work

Five directions follow directly from these results, listed roughly in order of how much they would add.

**Build the fuel transition into the model rather than leaving it to be inferred.** This is the most promising direction by a wide margin. Section 5.4 shows that four per-fuel growth factors take persistence from 0.8668 to 0.9957, and Section 6.4 shows that CatBoost captured 90.9 percent of that gap using a general-purpose learner with no knowledge of the structure. A two-stage design that forecasts those four factors explicitly with a small time-series model, and applies them to a persistence baseline, would very likely beat every learner benchmarked here at a fraction of the cost. It would also be far easier for a planner to explain, since the entire model would reduce to four numbers and a multiplication.

**Replace the single-year test with rolling-origin evaluation.** Scoring on every available transition rather than one would give the paired Wilcoxon and Holm-Bonferroni tests specified in Section 5.12 enough comparisons to separate adjacent ranks properly, and would establish whether CatBoost's margin is stable or particular to the 2024-to-2025 transition. It would also allow the seed sensitivity that Section 6.10 flags as unverified to be measured directly.

**Build the ensemble for diversity rather than accuracy.** The stacking fusion finished below its best member because the candidates are too similar, all estimating the same four growth factors from the same features. Pairing a boosting model with a genuine time-series forecaster and a share model, which fail in different places, is far more likely to beat CatBoost than another blend of tree-based learners.

**Add a model class that can extrapolate.** Excluding `Year` was necessary because tree models cannot predict outside their training range, but it means no entry in this benchmark can express a trend directly. A linear or state-space component fitted per fuel type would be able to, and comparing it against the tree ensembles on the same protocol would show how much the exclusion cost.

**Repeat the whole procedure on a genuine manufacturer sales file.** The audit sequence, the split comparison, the leakage test and the baseline discipline are all dataset-independent, but the ranking reported here comes from data generated with independent marginals. Applying the same procedure to a real file with promotions, pricing and supply signals is the only way to learn whether the ordering survives contact with data that was not synthesised, and it is the direction that would turn a methodological contribution into a deployable one.

---

\newpage

# Chapter 8
# Bibliography

[1] Z. Xia, S. Xue, L. Wu, J. Sun, Y. Chen and R. Zhang, "ForeXGBoost: passenger car sales prediction based on XGBoost," *Distributed and Parallel Databases*, vol. 38, no. 3, pp. 713-738, 2020.

[2] P. Wachter, T. Widmer and A. Klein, "Predicting automotive sales using pre-purchase online search data," in *Proc. Federated Conf. Computer Science and Information Systems (FedCSIS)*, IEEE, 2019, pp. 569-577.

[3] W. Liu, Z. Zhang, Y. Bai, Y. Liu, A. Yang and J. Li, "A DeepFM-based non-parametric model enabled big data platform for predicting passenger car sales in sustainable way," *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 12, pp. 16018-16028, 2023.

[4] V. Shymanskyi and V. Liaskovets, "Cascade model for price and time of car sales prediction," in *ProfIT AI*, 2023, pp. 152-167.

[5] F. Du, Y. Feng and L. He, "A hybrid deep learning model for car sales forecasting," in *Proc. 6th Int. Conf. Big Data Economy and Information Management*, 2025, pp. 1411-1419.

[6] C. C. Yun, S. Abdipoor, A. P. A. Majeed, D. O. Alebiosu, W. S. N. Aiza and M. B. Jasser, "A machine learning approach to forecast car valuation in the automotive industry," in *Proc. IEEE Int. Conf. Automatic Control and Intelligent Systems (I2CACIS)*, IEEE, 2026, pp. 383-388.

[7] A. ElQady, G. Elkhayat and A. A. Amer, "Hybrid clustering-enhanced ensemble learning for large-scale used-car price range classification," in *Proc. Int. Conf. Machine Intelligence and Smart Innovation (ICMISI)*, IEEE, 2026, pp. 379-386.

[8] P. Sasikala, B. Shadaksharappa, E. Uvarani and S. Sujatha, "Classifying BMW car sales patterns with recurrent neural networks," in *Proc. 9th Int. Conf. I-SMAC (IoT in Social, Mobile, Analytics and Cloud)*, IEEE, 2025, pp. 1469-1474.

[9] A. Semwal and S. K. Sharma, "Deep learning and traditional algorithms: a comparative study on predicting second-hand car prices," in *Proc. 3rd IEEE Int. Conf. Industrial Electronics: Developments and Applications (ICIDeA)*, IEEE, 2025, pp. 1-6.

[10] A. Sherki, P. Bandhate, T. Thete, F. Habib, P. Zambre and K. Bhoyar, "Machine learning models for predicting resale value of car," in *Proc. 2nd Int. Conf. Emerging Trends in Engineering and Medical Sciences (ICETEMS)*, IEEE, 2024, pp. 367-374.

[11] R. B. A. Supleo, R. G. De Luna and A. C. Padilla, "Predicting used car prices in Metro Manila using artificial neural networks on web-scraped data," in *Proc. 7th Int. Conf. Informatics and Computational Sciences (ICICoS)*, IEEE, 2024, pp. 30-35.

[12] Dhrubang, "Mercedes Global Car Sales 2020-2025," Kaggle, 2026. [Online]. Available: https://www.kaggle.com/datasets/dhrubangtalukdar/mercedes-global-car-sales-2020-2025

[13] C. S. S. Harsha, V. A. Sai, S. M. Kaif, G. Dinesh and S. Shareefunnisa, "Prediction of car sales price trends using ensembling models," in *Proc. 8th Int. Conf. Inventive Systems and Control (ICISC)*, IEEE, 2024, pp. 234-239.

[14] P. H. Putra, A. Azanuddin, B. Purba and Y. A. Dalimunthe, "Random forest and decision tree algorithms for car price prediction," *Jurnal Matematika Dan Ilmu Pengetahuan Alam LLDikti Wilayah 1 (JUMPA)*, vol. 3, no. 2, pp. 81-89, 2023.

[15] H. Zhang, "Prediction of used car price based on LightGBM," in *Proc. 5th Int. Conf. Advanced Electronic Materials, Computers and Software Engineering (AEMCSE)*, IEEE, 2022, pp. 327-332.

[16] S. Jawed, J. Stening and L. Schmidt-Thieme, "Pricing used vehicles at Volkswagen Financial Services AG," in *Proc. IEEE Int. Conf. Big Data*, IEEE, 2023, pp. 1736-1743.

[17] T. Chen and C. Guestrin, "XGBoost: a scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785-794.

[18] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye and T.-Y. Liu, "LightGBM: a highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30*, 2017, pp. 3146-3154.

[19] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush and A. Gulin, "CatBoost: unbiased boosting with categorical features," in *Advances in Neural Information Processing Systems 31*, 2018, pp. 6638-6648.

[20] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5-32, 2001.

[21] P. Geurts, D. Ernst and L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, no. 1, pp. 3-42, 2006.

[22] Y. Gorishniy, I. Rubachev, V. Khrulkov and A. Babenko, "Revisiting deep learning models for tabular data," in *Advances in Neural Information Processing Systems 34*, 2021, pp. 18932-18943.

[23] R. Shwartz-Ziv and A. Armon, "Tabular data: deep learning is not all you need," *Information Fusion*, vol. 81, pp. 84-90, 2022.

[24] L. Grinsztajn, E. Oyallon and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" in *Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track*, 2022.

[25] S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, "Leakage in data mining: formulation, detection, and avoidance," *ACM Transactions on Knowledge Discovery from Data*, vol. 6, no. 4, pp. 1-21, 2012.

[26] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *International Journal of Forecasting*, vol. 22, no. 4, pp. 679-688, 2006.

[27] S. Makridakis, E. Spiliotis and V. Assimakopoulos, "The M4 competition: 100,000 time series and 61 forecasting methods," *International Journal of Forecasting*, vol. 36, no. 1, pp. 54-74, 2020.

[28] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *Journal of Machine Learning Research*, vol. 7, pp. 1-30, 2006.

[29] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80-83, 1945.

[30] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65-70, 1979.

[31] A. E. Hoerl and R. W. Kennard, "Ridge regression: biased estimation for nonorthogonal problems," *Technometrics*, vol. 12, no. 1, pp. 55-67, 1970.

[32] T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21-27, 1967.

[33] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273-297, 1995.

[34] J. Bergstra, R. Bardenet, Y. Bengio and B. Kégl, "Algorithms for hyper-parameter optimization," in *Advances in Neural Information Processing Systems 24*, 2011, pp. 2546-2554.

[35] T. Akiba, S. Sano, T. Yanase, T. Ohta and M. Koyama, "Optuna: a next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2019, pp. 2623-2631.

[36] C. L. Lawson and R. J. Hanson, *Solving Least Squares Problems*. Englewood Cliffs, NJ, USA: Prentice-Hall, 1974.

[37] E. H. Simpson, "The interpretation of interaction in contingency tables," *Journal of the Royal Statistical Society, Series B*, vol. 13, no. 2, pp. 238-241, 1951.

[38] H. Cramér, *Mathematical Methods of Statistics*. Princeton, NJ, USA: Princeton University Press, 1946.

[39] D. H. Wolpert, "Stacked generalization," *Neural Networks*, vol. 5, no. 2, pp. 241-259, 1992.

[40] F. Pedregosa et al., "Scikit-learn: machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.

---

\newpage

# Chapter 9
# Individual Contribution

**Prerona Karmakar — 23051689**

Prerona Karmakar led the audit stage, which is the part of this project that changed its direction. She wrote the streaming pass that reads the 570 megabyte source file in chunks and produces the complete column profile in Tables I to V, including the check that identified `Region` and `Sales Volume` as constant columns and therefore removed the file's most natural prediction target before any modelling began.

She carried out the structural audit that rejected all three obvious framings. That work included measuring the eta squared of base price grouped by car model at 0.7648, which is the reference that exposes a gradient booster's R² of 0.7705 on price as a recovered lookup table, and computing Cramér's V for every attribute pair inside every year on unit-weighted tables covering all 12.1 million rows, which is the set of eighteen measurements that closes the fuel-type classification framing.

She identified the Simpson's paradox in the horsepower-price relationship, computing the correlation both pooled and within each of the seventeen car models to show it falling from 0.4425 to a per-model mean of −0.0027, and produced the full correlation matrix in both forms so that the confound is visible in one place. She established the three price bands and their membership, and she ran the fuel-transition analysis in Section 5.4, including the per-fuel persistence breakdown and the four growth factors that Chapter 6 uses to locate the entire benchmark.

She wrote the aggregation and its verification, and produced the exploratory figures covering the marginals, the yearly totals, the price tiers, the Simpson's paradox scatter, the correlation matrices, the independence measurements and the fuel transition.

For the report she wrote Chapter 1, Chapter 3, Sections 5.1 to 5.5, and Section 6.4, and prepared the front matter.

**Aadi Poddar — 23051641**

Aadi Poddar led the modelling and evaluation stages. He designed and ran the split-protocol comparison in Section 5.6, holding a single reference model fixed and varying only the holdout rule, which produced the finding that the protocol moves R² by 0.2795 and is nearly three times larger than the entire spread between the ten tuned models.

He built the sixteen-feature matrix, including the six history features derived strictly from earlier years, the training-only marginal shares and the imputation medians. He then audited those features for leakage, identified the sampling-precision channel in the aggregated cell descriptors, measured it against its theoretical slope of −0.5, and implemented the lagged replacement that removed it while retaining the legitimate signal.

He implemented all ten models and the four encoding views they consume, designed the Optuna tuning framework with its per-model trial budgets, and ran the full 346-trial search against the validation year. He implemented the non-negative least squares stacking fusion and the evaluation module that computes all six metrics plus the four training-free baselines through one shared function, so that no metric difference can arise from a difference in how a score was computed.

He produced the results figures covering the split protocols and baselines, the target distribution, the leakage signature, the leaderboard, the headroom decomposition, the cost against accuracy plot and the metric rank crossings, and wrote the ten Excel workbooks that every table in this report was generated from.

For the report he wrote Chapter 2, Chapter 4, Sections 5.6 to 5.14, Sections 6.1 to 6.3 and 6.5 to 6.10, and Chapter 7.

**Joint work**

Both members jointly designed the study and agreed at the outset that no modelling code would be written until the file had been audited, which is the decision the entire project rests on. Each rejected framing was checked independently by both before it was discarded, and the full pipeline was re-run whenever a design decision changed so that the effect could be measured rather than argued about. The discussion, conclusion and future-work sections were written together.

---
