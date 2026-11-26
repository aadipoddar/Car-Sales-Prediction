# Audit Before You Model: A Leakage-Controlled Benchmark of Ten Machine Learning Models for Vehicle Configuration Demand Forecasting

**Author Name¹, Supervisor Name²**
¹²*Department of Computer Science and Engineering*
*Institution Name, City, Country*
*email@institution.edu*

---

## Abstract

We benchmark ten machine learning models and a stacking fusion on 12,132,666 Mercedes-Benz sales records. An audit finds two of nine columns constant and all three obvious targets degenerate: sales volume is always one, base price is a tier lookup, and fuel type is independent of everything else within a year. We therefore aggregate into 7,686 configuration cells and forecast units sold. A random split scores 0.9884 and means nothing, because every configuration recurs yearly, so we use a temporal split and remove a leak in which cell means encode the cell count. CatBoost leads at 0.984 and the fusion reaches 0.970. Every model beats the free baseline of copying last year's count, 0.8668, but unevenly: the best cuts the average error from 434 vehicles to 150, the weakest barely moves. Given the four true fuel growth rates, that same baseline reaches 0.9957, so the task is mostly estimating four numbers, and the best model gets 91 percent of the way there.

**Index Terms**—Automotive demand forecasting, benchmark validity, CatBoost, data audit, data leakage, FT-Transformer, gradient boosting, tabular machine learning, temporal validation, time-series baselines.

---

## I. INTRODUCTION

The car industry is one of the largest manufacturing sectors in the world, and the number of vehicles it sells is watched far beyond the companies themselves. Tens of millions of new cars are sold every year, each one the end point of a long chain that runs from steel and semiconductors through assembly plants, transport ships and dealer lots. A single sale therefore stands for a great deal of committed work and money. Governments read national car sales as a sign of household confidence, suppliers read them as a signal of orders to come, and manufacturers read them as the score by which a model year is judged. Because so much depends on the count, the industry has recorded sales in fine detail for decades, and those records are now among the largest structured datasets in any consumer market.

What makes the count hard to plan for is that a modern car is not one product but many. A single nameplate is offered in several colours, more than one engine, and a list of options, so one model can leave the factory in hundreds of distinct forms. Each of those forms has its own parts list, its own supplier orders and its own build slot. Meanwhile the lead time between deciding to build a car and selling it is measured in months, not days. Demand can move in that window for reasons no dealer controls: fuel prices, interest rates, a change in tax rules, or a shortage of one component. The years covered by the data used here included exactly such shocks, and they are a reminder that the recent past is a useful guide to the near future but never a guarantee.

The largest change now running through the sector is the move away from petrol and diesel towards hybrid and electric power. This shift does not affect every part of the market evenly. Body styles, colour preferences and trim choices tend to drift slowly, while the share of each fuel type can move by several percentage points in a single year. A forecasting method that assumes next year looks like last year will therefore hold up well on the stable attributes and fail on the one that is actually moving. This uneven behaviour is the central fact of the dataset studied in this paper, and much of our analysis is devoted to measuring it rather than assuming it.

Car makers decide how many vehicles to build months before anyone buys them. Those decisions are made for each version of each car, not for the brand as a whole: how many black diesel C-Class with a turbo, how many white electric GLC without one. Get the number too high and unsold cars sit on lots. Get it too low and buyers walk to another showroom. So a forecast that works at the level of a single build configuration is worth real money, and it is the level at which this paper works.

Machine learning papers on sales data usually follow one recipe. Take a public table, pick a column to predict, split the rows at random, train eight or ten models, and report the one with the highest score. The recipe is easy to follow and it almost always produces a large number. What it does not do is check whether the column being predicted can be predicted at all, or whether the split being used asks the model a real question. When those two checks are skipped, a high score can mean the model is good, or it can mean the task was empty. The reader cannot tell which.

This paper puts the checks first. We use a public collection of 12,132,666 Mercedes-Benz sales records spanning 2020 to 2025, distributed with nine columns per row. On the surface it looks like a rich file: seventeen car models, ten colours, four fuel types, a turbo flag, a price, a horsepower figure, a region, and a sales volume. We ran a full audit of all 12.1 million rows before writing a single line of modelling code, and the audit changed the entire study.

The audit found that two of the nine columns carry no information at all. `Region` holds the single value "Global" on every row, and `Sales Volume` holds the value 1 on every row. One row is one car. That second finding alone removes the most natural target in the file: you cannot regress on a column whose variance is zero. We then tested the two remaining obvious targets and both failed as well. Base price turns out to be a uniform draw from one of three bands, and which band a car falls in is decided entirely by its model name. A gradient booster reaches an R² of 0.7705 on price, against a ceiling of 0.7648 set by the model-name lookup itself, so the model has recovered the lookup and nothing more. Fuel type is worse still. Measured on all 12.1 million rows, its association with `Model`, `Color` and `Turbo` inside any single year never exceeds a Cramer's V of 0.0018, so there is nothing for a predictor to condition on.

A fourth finding explains why the file looks more informative than it is. Across all rows, horsepower and price correlate at 0.4425, which looks like a genuine engineering relationship. Inside each of the seventeen car models, that correlation is zero: the mean across models is −0.0027 and the largest magnitude anywhere is 0.0187. The overall figure is produced entirely by the price tiers, since expensive models also happen to be powerful ones. This is Simpson's paradox in its textbook form, and any study that reported the pooled 0.4425 as a finding would be reporting an artefact of the tier structure.

That left one route to a well-posed problem. Individual rows carry no learnable target, but counts of rows do. Grouping the file by model, year, colour, fuel type and turbo flag produces 7,686 cells whose unit counts range from 1 to 48,862 with a median of 296. Demand exists at this level even though it does not exist at the row level, and the aggregation is exact: the cell counts sum back to 12,132,666. Everything after this point in the paper predicts that count.

The next decision mattered more than any model choice. Splitting the 7,686 cells at random gives an R² of 0.9884, and holding out whole unseen configurations gives 0.9859. Both look excellent and both are meaningless, because each of the 1,360 configurations appears in nearly every one of the six years. A random split therefore shows the model the same configuration's sales level during training and then asks it to recall that level, which is memory rather than forecasting. Training on 2021 to 2024 and testing on 2025 is the only protocol here that asks for something genuinely unknown, so it is the one we report.

Once the split is honest, the reference point changes too. Predicting that each configuration sells exactly what it sold last year requires no training whatsoever and reaches an R² of 0.8668 on the 2025 test year. Against a baseline of zero, every model in this study looks like a success; against 0.8668 the table separates into models that genuinely add something and models that barely do. Our best entry more than doubles the improvement of our worst, and one model that appears to succeed on R² turns out to be no better than the baseline on mean absolute error. We therefore place four training-free baselines in the same table as the models rather than mentioning them in passing.

We also found and removed a subtle leak. When we aggregate, each cell carries the mean price and mean horsepower of the cars inside it. For a cell holding *n* cars, that mean is the average of *n* draws from a fixed band, so how far it sits from the band centre shrinks as *n* grows. The distance therefore encodes the count we are trying to predict. We measured the effect at a correlation of −0.4825 between the log deviation of horsepower and the log count, against a theoretical value of −0.5 for pure sampling noise. Replacing the same-year descriptors with their previous-year values, which a forecaster would genuinely know, costs only 0.0037 in R² and removes the channel.

Finally, we identified what there actually is to learn. Of the four configuration attributes, only fuel type has a mix that moves: petrol falls from 67.96% of units in 2020 to 24.96% in 2025 while electric rises from nothing to 30.00%. Colour, turbo and model shares are flat to within 0.07 percentage points across all six years. Persistence fails precisely where the mix is moving, scoring 0.4438 on diesel cells and 0.9925 on hybrid ones. If persistence is handed the four true per-fuel growth factors, its R² rises from 0.8668 to 0.9957. That single measurement explains the entire results table: every strong model in this study is estimating those four numbers, and the models that score highest are the ones that estimate them best.

The contributions of this work are as follows.

- A full-file audit of a public 12.1-million-row sales table, showing that two columns are constant, that the three obvious prediction targets are constant, saturated and structureless respectively, and that the apparent horsepower–price relationship is a tier artefact with a within-group correlation of zero.
- A demonstration that the split protocol, not the model, decides the headline number on this data: 0.9884 under a random split and 0.9859 under a group holdout against a persistence baseline of 0.8668 under the temporal split that the data actually calls for.
- The identification, measurement and repair of a sampling-precision leak in aggregated cell descriptors, a failure mode that appears whenever a per-group mean is used as a feature for predicting that group's size.
- An oracle decomposition showing that the year total contributes only 0.02 R² while the four per-fuel growth factors contribute 0.13, which pins down what any model on this data is learning.
- A ten-model benchmark spanning linear, kernel, tree, boosting and attention-based tabular families, plus a non-negative least squares stacking fusion, tuned with Optuna against a held-out validation year, scored exactly once on a frozen test year, and reported on six complementary error metrics rather than a single headline number. The six metrics rank the table differently below the top two, and we treat that disagreement as a result rather than as noise to be averaged away.

The rest of the paper is organised as follows. Section II reviews related work. Section III describes the dataset, the preprocessing, the splitting protocol, the model workflow, the correlation structure, the structural audit and the leakage audit. Section IV describes each of the ten models and the hyper-parameters searched. Section V defines the evaluation metrics. Section VI presents the results. Section VII discusses them, Section VIII states limitations, and Sections IX and X give the conclusion and future work.

---

## II. RELATED WORK

### A. Demand Forecasting in the Automotive Industry

Vehicle demand forecasting has a long history in operations research, where it is usually posed as a time-series problem on monthly or quarterly totals for a region or a nameplate. Classical treatments apply exponential smoothing or ARIMA-family models to those aggregates. The difficulty in practice is that planning happens at a finer grain than the series that are easy to model: a plant needs a number for each build combination, not for the brand. Splitting a brand-level forecast down to configurations requires a share model, and the share model is where most of the error lives. Our setup addresses the same structural problem from the opposite direction, forecasting each configuration directly and treating the brand total as an emergent quantity rather than an input.

### B. Gradient Boosting on Tabular Data

Gradient-boosted decision trees remain the default for tabular prediction. XGBoost [1] popularised a regularised second-order formulation with efficient histogram splitting. LightGBM [2] added leaf-wise growth with gradient-based sampling and exclusive feature bundling, which reduced training time substantially on wide data. CatBoost [3] took a different angle, addressing the target leakage that ordinary target encoding introduces by computing category statistics in a randomly permuted order, so that a row's encoding never uses its own label. That mechanism is directly relevant here, because every one of our features is either a low-cardinality category or a lagged count, which is the regime CatBoost was designed for. Random forests [4] and extremely randomised trees [5] provide the bagged counterparts, trading the sequential error-correction of boosting for variance reduction through averaging.

### C. Deep Learning for Tabular Data

Attention-based architectures reached tabular data later than text or images. The FT-Transformer of Gorishniy et al. [6] is the current reference design: each feature, numeric or categorical, is embedded as a token, a classification token is prepended, and standard pre-norm transformer blocks let attention run across features rather than across a sequence. The appeal is that feature interactions are learned rather than specified. Two careful evaluations have since tempered expectations. Shwartz-Ziv and Armon [7] found that boosted trees beat deep tabular models on most benchmark datasets once tuning budgets were equalised, and Grinsztajn et al. [8] traced the gap to specific inductive biases, chiefly the rotation invariance of neural networks and their difficulty with uninformative features and irregular target functions. Both papers report that the neural advantage, where it exists, appears at large sample sizes. With 4,984 training rows our study sits well inside the regime where trees are expected to win, and we report the FT-Transformer result on that understanding rather than as a failure of the architecture.

### D. Data Leakage and Benchmark Validity

Kaufman et al. [9] gave the standard taxonomy of leakage in predictive modelling, distinguishing leakage in training examples from leakage in features, and noted that the second kind is harder to detect because the offending feature is usually one the analyst constructed themselves. Recent surveys of applied machine learning have found leakage to be widespread and often invisible in published results. The specific channel we document — a per-group summary statistic whose sampling error encodes the group size — belongs to that second category and, to our knowledge, has not been described in the demand-forecasting setting. It is a general hazard: any pipeline that aggregates transactions into cells and then feeds the cell's mean of some attribute back as a feature is exposed to it.

### E. Forecast Evaluation and the Role of Baselines

Hyndman and Koehler [10] argued that forecast accuracy must be reported relative to a naive method, and introduced scaled error measures for exactly that purpose. The M-competitions [11] reinforced the point empirically: across thousands of series, simple methods are difficult to beat, and complex methods that do not clear a naive benchmark are not improvements. That literature is the reason four training-free baselines appear in our main results table rather than in a footnote. For comparing several models on one test set, Demšar [12] recommended non-parametric tests, and we follow the standard practice of the paired Wilcoxon signed-rank test [13] for continuous errors, with Holm's step-down correction [14] for multiple comparisons.

TABLE I
COMPARATIVE SUMMARY OF MODEL FAMILIES CONSIDERED

| Family | Typical strength | Typical weakness | Suits this data? |
|---|---|---|---|
| Linear (ridge) [15] | Fast; stable; interpretable coefficients | Cannot represent interactions | Only after log transform |
| Instance-based (k-NN) [16] | No training; adapts to local structure | Suffers in high dimension; needs scaling | Weak; one-hot inflates distance |
| Kernel (SVR) [17] | Non-linear via kernel trick | Scales poorly; sensitive to scaling | Moderate at this size |
| Single tree | Fully interpretable; handles mixed types | High variance; no smoothing | Useful as a reference |
| Bagged trees [4], [5] | Variance reduction; little tuning needed | Cannot extrapolate beyond training range | Good |
| Boosted trees [1], [2], [3] | Best-in-class on tabular data | Many hyper-parameters; can overfit small data | Best fit |
| Attention-based [6] | Learns interactions without specification | Needs large *n*; slow on CPU | Under-powered at 4,984 rows |

---

## III. PROPOSED METHOD

### A. Dataset Used

We use the public *Mercedes Global Car Sales 2020–2025* collection, a single comma-separated file of 12,132,666 rows and nine columns occupying 570.3 MB, downloaded programmatically so that the exact version is reproducible. Each row represents one vehicle sold. The columns are `Model` (17 values, most frequent GLC at 17.24%), `Year` (2020 to 2025), `Region` (1 value), `Color` (10 values, most frequent Black at 24.99%), `Fuel Type` (4 values: Petrol 47.98%, Diesel 21.20%, Hybrid 19.57%, Electric 11.25%), `Base Price (USD)` (mean \$104,216.92, range \$35,000 to \$411,246), `Horsepower` (mean 367.46, range 150 to 831), `Sales Volume` (1 value) and `Turbo` (Yes 85.48%, No 14.52%). There are no missing cells anywhere in the file. Two columns are constant and carry zero information: `Region` is "Global" on every row and `Sales Volume` is 1 on every row. Row counts per year run 1,776,180 in 2020, 2,039,570 in 2021, 2,000,390 in 2022, 2,301,289 in 2023, 2,111,247 in 2024 and 1,903,990 in 2025, a year-on-year pattern that rises and falls with no trend, the ratios being 1.148, 0.981, 1.150, 0.917 and 0.902.

![Marginals](paper_figures/Fig01_Marginals.png)

Fig. 1. Marginal distributions of every categorical column, measured on all 12,132,666 rows.

![Units by year](paper_figures/Fig02_Units_By_Year.png)

Fig. 2. Total units sold per year. The level rises and falls with no trend, the year-on-year ratios being 1.148, 0.981, 1.150, 0.917 and 0.902. Section III-G shows that this wandering level accounts for very little of the forecasting difficulty.

TABLE II
DATASET INVENTORY, MEASURED FROM THE SOURCE FILE

| Property | Value |
|---|---|
| File | `mercedes_benz_sales_2020_2025.csv` |
| Size on disk | 570.3 MB |
| Rows | 12,132,666 |
| Columns | 9 |
| Missing cells | 0 |
| Constant columns | `Region`, `Sales Volume` |
| Distinct car models | 17 |
| Distinct configurations (model × colour × fuel × turbo) | 1,360 |
| Observed configuration-years | 7,686 of 8,160 possible |
| Configurations present in all six years | 975 |
| Price bands | 3 (≈\$68k, ≈\$114k, ≈\$256k) |
| η² of price explained by model name | 0.7648 |
| η² of horsepower explained by model name | 0.4230 |
| Horsepower–price correlation, pooled | 0.4425 |
| Horsepower–price correlation, within model (mean) | −0.0027 |

### B. Data Preprocessing

Preprocessing here means turning a transaction log into a forecasting problem, because the raw rows cannot support one. We drop the two constant columns, then aggregate by the five keys `Model`, `Year`, `Color`, `Fuel Type` and `Turbo`, summing `Sales Volume` to obtain the unit count for each cell and carrying up the mean price and mean horsepower of the cars inside it. The result is 7,686 cells built from 1,360 distinct configurations observed across six years, and the aggregation is checked by asserting that the cell counts sum exactly to the original row count. The unit counts are heavily right-skewed, running from 1 to 48,862 with a median of 296, a mean of 1,578.5 and a skewness of 4.886; the largest 10% of cells account for 65.35% of all units and 713 cells sell fewer than ten cars. Every model is therefore fitted on `log1p(units)` and its predictions inverted with `expm1` before scoring, so that a handful of very large cells cannot dominate the loss while all metrics remain in real units. Sixteen features are built: the four configuration attributes, six history features derived from the cell's own past (`lag1`, `lag2`, an expanding prior mean and prior maximum, the first difference and the ratio of consecutive lags), four marginal shares computed from the training years only, and the previous year's mean price and mean horsepower. Missing values, which occur only for a configuration's first observed year, are filled with training-set medians. `Year` itself is deliberately excluded, because tree models cannot extrapolate beyond the range they were trained on and a raw year index is therefore worse than useless when the test year lies outside that range by construction.

![Target distribution](paper_figures/Fig03_Target_Distribution.png)

Fig. 3. Distribution of units per configuration cell, raw and after the `log1p` transform. The transform is what makes a single loss function work across a range spanning four orders of magnitude.

### C. Data Splitting

The splitting decision is the most consequential one in this study, so we measured it instead of assuming it. Holding a single reference gradient booster fixed and changing only the protocol, a random 80/20 split of the 7,686 cells returns R² = 0.9884, a group holdout that removes whole unseen configurations returns 0.9859, training on years up to 2024 and testing on 2025 returns 0.7089, and training only up to 2023 while still testing on 2025 returns 0.1764. The first two figures are near-perfect and worthless. Each of the 1,360 configurations recurs in nearly every year, so a random split lets a model see that configuration's sales level during training and then asks it to recall the level rather than forecast it; the group holdout fails for the related reason that a configuration's level is largely determined by its attributes, which the model has seen on other configurations. Only the temporal protocols ask for a quantity that is genuinely unknown at training time. We therefore fix a single three-way temporal partition and freeze it: 2021 to 2023 for fitting during the hyper-parameter search (3,637 cells), 2024 as the validation year for tuning and for fitting the fusion weights (1,347 cells), 2021 to 2024 for the final refit (4,984 cells), and 2025 as the test year, scored exactly once (1,343 cells). The year 2020 supplies lag values but contributes no training rows of its own, since its own lags are undefined. Every feature is derived only from rows strictly earlier than the test year.

![Splits and baselines](paper_figures/Fig04_Splits_And_Baselines.png)

Fig. 4. Left: the same model under four split protocols. Right: four training-free baselines on the temporal protocol. Only the split changes between the four bars on the left, so every difference is caused by the protocol.

### D. Model Workflow

All ten models consume the same frozen partition and the same sixteen features, but each family receives the encoding it actually needs rather than one compromise matrix imposed on all of them. Ridge, k-nearest neighbours and the support vector machine receive one-hot categorical columns with every column standardised, since distance-based and coefficient-based methods require comparable scales and must not be given a false ordering. The decision tree, random forest and extra trees receive the same one-hot columns unscaled, because scikit-learn's tree implementations have no native categorical support and ordinal codes would invent an order among colours that does not exist. XGBoost, LightGBM and CatBoost receive ordinal codes with the four attributes declared as categorical, since all three split on categories natively. The FT-Transformer receives a tokenised view: an integer index per categorical level and separately standardised numeric columns. The workflow then runs in five fixed stages. Every model is first fitted at library defaults and scored, so that the value of tuning can be measured rather than assumed. Optuna's tree-structured Parzen estimator then searches each model's hyper-parameters for a fixed budget of trials, maximising R² on the 2024 validation year using models fitted on 2021 to 2023, with the test year playing no part. Each model is refitted with its selected parameters on 2021 to 2024 and scored once on 2025. Finally the ten test-year prediction vectors are combined by a stacking fusion whose weights are fitted on the validation year, described in Section IV-L, and that blend is scored on 2025 alongside its members.

![Model workflow](paper_figures/Fig05_Model_Workflow.png)

Fig. 5. The modelling pipeline. The aggregated cells pass through feature construction into the frozen temporal split, then fan out into four encoding views, one per model family, so that no family is handicapped by a representation built for another. Optuna selects each model's parameters on the validation year alone, every model is refit on 2021 to 2024, and the test year is predicted exactly once. The ten prediction vectors then feed the stacking fusion, and all eleven entries are scored on the same six metrics against naive persistence.

### E. Correlation Matrix

The correlation structure of this file is a warning rather than a guide, and Fig. 6 shows why. Pooled across all rows, base price correlates with horsepower at 0.4425 and with a tier index at 0.7148, which invites the reading that powerful cars cost more. Computed inside each of the seventeen car models, the same price–horsepower correlation is 0.0001 on average, with a per-model mean of −0.0027 and a largest absolute value of 0.0187 across all seventeen. The pooled figure is produced entirely by the three price bands: seven models sit at roughly \$68,000, two at roughly \$114,000 and eight at roughly \$256,000, and the expensive bands also contain the powerful cars, so the two variables move together across bands while being independent within them. This is Simpson's paradox, and it means the only honest statement about the pair is that price and power are unrelated once the model name is known. The categorical attributes are almost as uninformative about each other. Measuring association with Cramér's V on unit-weighted contingency tables, colour against fuel type gives 0.0008, colour against turbo 0.0011 and fuel type against turbo 0.0004, all indistinguishable from independence. The single real interaction is model against turbo at V = 0.0600 with p ≈ 0, driven by the six AMG variants and the G-Class running turbo on roughly 95% of units against roughly 85% for the regular range. The one pair that does carry a genuine signal is year against fuel type, where year correlates at 0.3133 with an electric indicator and 0.2892 with a hybrid indicator; Section III-G shows that this drift is the only forecastable structure in the file.

![Correlation matrix](paper_figures/Fig06_Correlation_Matrix.png)

Fig. 6. Correlation matrix computed pooled (left) and within price tier (right). The price–horsepower cell falls from 0.4425 to 0.0001, which is the signature of confounding rather than of a weak relationship.

![Simpson's paradox](paper_figures/Fig07_Simpsons_Paradox.png)

Fig. 7. Horsepower against price, coloured by car model. The upward slope is entirely between the three price bands; inside each model the cloud is flat.

### F. Structural Audit and Degenerate Framings

Before adopting the aggregated target we tested the three framings a reader would expect, and Table III records the outcome of each. Predicting `Sales Volume` is impossible because the column is constant at 1 with variance zero; there is nothing to regress. Predicting `Base Price (USD)` is possible but empty: a histogram gradient booster with access to every other column reaches R² = 0.7705, while the model name alone explains η² = 0.7648 of price variance, so the booster has recovered a seventeen-entry lookup table and added 0.0057. The remaining variance is the uniform noise inside each band and is unlearnable by construction. Predicting `Fuel Type` fails outright, and we close it with an association test rather than a fitted classifier, because the association is what the framing actually depends on. Measured on unit-weighted contingency tables over all 12.1 million rows, and computed inside each year separately so that the yearly drift in the mix cannot masquerade as structure, the Cramer's V between fuel type and `Model`, `Color` or `Turbo` never rises above 0.0018 in any of the eighteen year-by-attribute tests. For scale, the one real interaction in the file, model against turbo, sits at 0.0600. Nothing in the file conditions fuel type, so the best available predictor is the year's own marginal, which is a lookup table rather than a model. Fig. 10 shows all eighteen values. Reporting any of these three framings with a high-looking score would have been straightforward and would have been misleading, and we regard documenting them as a contribution rather than as preliminary work.

TABLE III
THE THREE OBVIOUS FRAMINGS, ALL TESTED AND ALL REJECTED

| Framing | Task | Model score | Reference | Verdict |
|---|---|---|---|---|
| Predict `Sales Volume` | Regression | — | variance = 0 | Ill-posed: column is constant at 1 |
| Predict `Base Price (USD)` | Regression | R² = 0.7705 | η²(Model) = 0.7648 | Saturated: recovers a tier lookup and no more |
| Predict `Fuel Type` | Association | max V = 0.0018 | independence = 0 | No conditional signal: a year-indexed marginal |
| **Predict units per configuration** | **Regression** | **see Section VI** | **persistence = 0.8668** | **Well-posed after aggregation** |

![Price tiers](paper_figures/Fig08_Price_Tiers.png)

Fig. 8. Base price by car model. Seventeen models collapse onto three bands, and every model inside a band shares its mean, standard deviation, minimum and maximum to three significant figures.

### G. What There Is To Learn: The Fuel Transition

Having established a well-posed target, we asked what about it is actually forecastable, and the answer is unusually clean. Of the four configuration attributes, only fuel type has a mix that changes over time. Petrol falls from 67.96% of units in 2020 to 24.96% in 2025, diesel from 30.04% to 10.03%, while hybrid rises from 2.00% to 35.01% and electric from zero to 30.00%. Over the same six years the colour shares move by at most 0.07 percentage points, the turbo share by 0.03, and the model shares by 2.01, all of which is sampling noise. The consequence shows up immediately in the baseline. Naive persistence scores R² = 0.9925 on hybrid cells, where the mix is nearly stable year on year, but only 0.4438 on diesel cells and 0.6104 on petrol cells, where it is collapsing. Persistence fails exactly where the mix is moving, and nowhere else. We then ran the decisive measurement. Rescaling each cell's persistence prediction by the true 2025 total lifts R² from 0.8668 only to 0.8873, so the year level contributes almost nothing. Rescaling instead by the four true per-fuel growth factors — 0.6021 for diesel, 0.6433 for petrol, 1.0516 for hybrid and 1.3556 for electric — lifts it to 0.9957 with mean absolute error falling from 434.5 units to 78.8. The task is therefore, almost exactly, the problem of estimating four numbers. This is the single most useful fact in the paper for interpreting Section VI, because it tells the reader what a model scoring 0.99 has learned and how much room was ever available above the baseline.

![Fuel transition](paper_figures/Fig09_Fuel_Transition.png)

Fig. 9. Left: fuel shares move sharply and almost linearly across the six years. Centre: the largest share swing for each of the four attributes on a logarithmic axis, showing that fuel moves 43.00 points while nothing else moves more than 2.01. Right: persistence R² broken out by fuel type, showing that the baseline fails precisely on the fuel types whose share is changing.

![Independence](paper_figures/Fig10_Independence.png)

Fig. 10. Cramér's V between fuel type and each other attribute, computed inside each year separately on unit-weighted contingency tables covering all 12,132,666 rows. Every one of the eighteen values is below 0.002, against 0.0600 for the one genuine interaction in the file. This is the measurement that closes the fuel-type framing, and it is why the study contains no classification task.

### H. Sampling-Precision Leakage Audit

One feature pair had to be removed, and the reason generalises beyond this dataset. Aggregation gives each cell the mean price and mean horsepower of the vehicles inside it. Because price and horsepower are drawn from a fixed band determined by the car model, a cell containing *n* vehicles has a mean that is the average of *n* draws from that band, so its distance from the band centre falls as σ/√n. That distance therefore encodes *n*, which is the very count being predicted. Under pure sampling noise the log of the deviation should fall with the log of the count at a slope of −0.5. We measure a correlation of −0.3871 between log deviation and log count for price and −0.4825 for horsepower, with fitted slopes of −0.217 and −0.294; the attenuation is expected, since the band centre is itself estimated from the same cells and the cells also vary genuinely across years. The channel is nonetheless real, and the fix is simple: use the previous year's cell descriptors, which a forecaster would actually know at prediction time. Under a fixed reference booster, dropping the descriptors entirely gives R² = 0.8552, the lagged versions give 0.9011, and the leaking same-year versions give 0.9048. The leak is therefore worth 0.0037 in R² — small, but it is measured rather than assumed, and the corrected features are what every result in Section VI uses. We note the general hazard: any pipeline that groups transactions into cells and then feeds a per-cell mean back as a feature for predicting that cell's size is exposed to this channel, and its size depends on how tight the underlying distribution is rather than on anything the analyst controls.

![Leakage signature](paper_figures/Fig11_Leakage_Signature.png)

Fig. 11. Left and centre: the deviation of each cell's mean from its band centre falls with cell size, the signature of σ/√n sampling error. Right: R² under three feature sets, showing that the leak is worth 0.0037 and that the lagged replacement retains almost all of the legitimate signal.

---

## IV. TECHNOLOGY USED

Every model in this section predicts `log1p(units)` and every prediction is inverted with `expm1` and clipped at zero before any metric is computed, so all reported errors are in real vehicles. Hyper-parameters were searched with Optuna's tree-structured Parzen estimator [18], [19] against R² on the 2024 validation year, with models fitted on 2021 to 2023; the 2025 test year was never visible to the search. The selected values are listed for each model below and collected in Table IV.

### A. Model 1 — Ridge Regression

Ridge regression [15] is the linear reference point, included so that the reader can see how much of the task is captured by a weighted sum of the features and how much requires structure. It fits ordinary least squares with an L2 penalty on the coefficients, which stabilises the solution when the one-hot design matrix has correlated columns, as it does here because the four attribute blocks are close to collinear with the marginal-share features derived from them. It receives the standardised one-hot view, since penalised coefficients are only comparable when the columns share a scale. The only hyper-parameter is the penalty strength α, searched on a logarithmic grid from 10⁻³ to 10³. Ridge cannot represent interactions, so any gap between it and the tree models is a direct measure of how much interaction structure the task contains; that gap turns out to be the largest in the table, which is itself informative.

*Result.* On the 2025 test year ridge reaches an R² of 0.895 with a mean absolute error of 534 vehicles, an RMSE of 937, a median absolute error of 177, an sMAPE of 62.8 and a log-space R² of 0.868. It places ninth of eleven on R² but last on every other metric, which is the signature of a model that gets the large cells roughly right and almost every individual cell wrong.

### B. Model 2 — k-Nearest Neighbours

The k-nearest-neighbours regressor [16] predicts a cell by averaging the units of the most similar cells in the training years, with similarity measured as Euclidean distance in the standardised one-hot space. It is included as the instance-based family representative and as a diagnostic: because it does no fitting at all beyond storing the training set, a strong k-NN result would indicate that the task is largely a matter of finding cells that look alike, while a weak one indicates that the useful signal lies in feature combinations that distance does not respect. We searched the neighbour count k from 2 to 40 and the weighting scheme over uniform and inverse-distance. The method is handicapped here by the one-hot encoding, which spreads thirty-three binary columns across the distance calculation and dilutes the eight numeric history features that carry most of the signal.

*Result.* k-NN finishes eleventh with an R² of 0.878, a mean absolute error of 444 vehicles, an RMSE of 1010, a median absolute error of 122, an sMAPE of 47.6 and a log-space R² of 0.922. Its gain over naive persistence is 0.011, the smallest in the study, and its mean absolute error is worse than the baseline's 434.4, so on the metric a planner would use it does not improve on copying last year's count at all.

### C. Model 3 — Support Vector Machine

Support vector regression [17] fits a function that is flat within an ε-insensitive tube around the training targets, penalising only points outside it, with non-linearity supplied by a radial basis function kernel. It is the kernel-method representative and is well suited to a training set of five thousand rows, a size at which its cubic-ish scaling is not yet a problem. Like the other dense models it receives the standardised one-hot view, since RBF distances are meaningless on unscaled columns. We searched the regularisation strength C from 0.1 to 300 on a log scale, the kernel coefficient γ over scikit-learn's `scale` and `auto` heuristics, and the tube width ε from 0.01 to 0.5 on a log scale. Because the target is in log space, ε is effectively a tolerance in relative rather than absolute units, which suits a variable spanning four orders of magnitude.

*Result.* Support vector regression places eighth with an R² of 0.898, a mean absolute error of 342 vehicles, an RMSE of 924, a median absolute error of 95, an sMAPE of 46.5 and a log-space R² of 0.922. It is the strongest of the three dense one-hot models on absolute error, beating ridge by 192 vehicles despite scoring only 0.003 higher on R².

### D. Model 4 — Decision Tree

A single CART regression tree is included for interpretability rather than accuracy. It recursively splits the feature space to minimise squared error in the log target, and its fitted structure can be read directly, which makes it the one model in the study whose decision process a planner could inspect without additional tooling. It receives the raw one-hot view. We searched maximum depth from 3 to 30 and minimum samples per leaf from 1 to 40, the two parameters that control the bias–variance trade-off in a single tree. Its role in the results table is to establish how much of the ensembles' advantage comes from the tree structure itself and how much from averaging many of them.

*Result.* The single tree scores an R² of 0.890 with a mean absolute error of 414 vehicles, an RMSE of 959, a median absolute error of 95, an sMAPE of 32.9 and a log-space R² of 0.960, ranking tenth. The contrast between its weak R² and its strong log-space R² shows where it fails: it handles the many small cells acceptably and misses badly on a handful of large ones, which is exactly the error pattern that averaging removes.

### E. Model 5 — Random Forest

The random forest [4] grows many trees on bootstrap samples of the training rows, restricting each split to a random subset of features, and averages their predictions. The two randomisation sources decorrelate the trees so that averaging cancels a large part of the variance a single tree suffers. It receives the raw one-hot view. We searched the number of trees from 200 to 900 in steps of 100, the maximum depth over unlimited, 8, 12, 16 and 24, the minimum samples per leaf from 1 to 16, and the fraction of features considered at each split from 0.3 to 1.0. One property matters for this task: a forest predicts by averaging training leaf values, so it cannot produce a value outside the range it saw during training. That is harmless here because we excluded `Year` and because the target is a level rather than a trend.

*Result.* The forest ranks fifth with an R² of 0.943, a mean absolute error of 270 vehicles, an RMSE of 690, a median absolute error of 56, an sMAPE of 27.2 and a log-space R² of 0.967. Averaging 800 trees cuts the single tree's mean absolute error by 144 vehicles, which measures the value of the ensemble alone, since both models saw the same encoding and the same rows.

### F. Model 6 — Extra Trees

Extremely randomised trees [5] follow the random forest recipe but push randomisation one step further: instead of searching for the best threshold on each candidate feature, they draw thresholds at random and keep the best of those. This lowers variance further and trains faster at the cost of higher bias on each individual tree. It receives the raw one-hot view and the same search space as the random forest. Its inclusion alongside the random forest isolates the effect of split randomisation while everything else — the ensemble size, the depth control, the feature subsampling and the encoding — is held identical, and the comparison between the two is therefore cleaner than a comparison between families.

*Result.* Extra Trees finishes sixth with an R² of 0.932, a mean absolute error of 301 vehicles, an RMSE of 754, a median absolute error of 53, an sMAPE of 30.7 and a log-space R² of 0.958. It sits just behind the random forest on five of the six metrics but ahead of it on median absolute error, so the extra randomisation helps on the typical cell and costs on the large ones.

### G. Model 7 — XGBoost

XGBoost [1] builds trees sequentially, each fitted to the gradient and Hessian of the loss with respect to the current ensemble's predictions, with explicit L1 and L2 penalties on leaf weights and a histogram-based split finder. It receives ordinal codes with the four attributes declared categorical, so that splits are made on category subsets rather than on an arbitrary numeric ordering. We searched the number of rounds from 200 to 1,200 in steps of 100, maximum depth from 3 to 12, learning rate from 0.01 to 0.3 on a log scale, row subsampling from 0.6 to 1.0, column subsampling from 0.6 to 1.0, L2 regularisation from 10⁻³ to 20 on a log scale, and the minimum child weight from 1 to 20. The last of these matters more than usual on this data, because 713 of the 7,686 cells sell fewer than ten vehicles and an unconstrained tree will happily build leaves that fit them individually.

*Result.* XGBoost ranks fourth with an R² of 0.952, a mean absolute error of 260 vehicles, an RMSE of 634, a median absolute error of 75, an sMAPE of 29.5 and a log-space R² of 0.964. Its selected configuration is unusually small — 200 rounds at depth 4 with a minimum child weight of 14 — which confirms that the regularising parameters, not the capacity ones, decide the outcome on a training set of this size.

### H. Model 8 — LightGBM

LightGBM [2] differs from XGBoost mainly in how it grows trees: it expands the leaf with the largest loss reduction rather than growing level by level, which produces deeper, less balanced trees for a given number of nodes and usually converges in fewer rounds. It also bundles mutually exclusive sparse features and subsamples rows by gradient magnitude. It receives the same ordinal-coded categorical view as XGBoost. We searched the number of rounds from 200 to 1,500 in steps of 100, the number of leaves from 8 to 160, the learning rate from 0.01 to 0.3 on a log scale, the minimum samples per leaf from 5 to 60, row and column subsampling from 0.6 to 1.0, and L2 regularisation from 10⁻³ to 20 on a log scale. Because leaf-wise growth overfits small datasets more readily than level-wise growth, the leaf count and minimum-samples parameters do most of the regularising work here.

*Result.* LightGBM takes third place among the fitted models with an R² of 0.956, a mean absolute error of 229 vehicles, an RMSE of 607, a median absolute error of 56, an sMAPE of 26.7 and a log-space R² of 0.968. It beats XGBoost on all six metrics on this data while using the same encoding, so the difference is attributable to leaf-wise growth rather than to the feature treatment.

### I. Model 9 — CatBoost

CatBoost [3] is the third boosting implementation and the one whose design most directly matches this data. Its distinguishing feature is ordered target statistics: instead of encoding a category by the mean target of all rows sharing it, which leaks that row's own label, it processes rows in a random permutation and encodes each row using only the rows before it. It also grows oblivious trees, in which every node at a given depth tests the same condition, acting as a strong regulariser and making inference fast. It receives ordinal codes with the four attributes passed through `cat_features`, so the ordered encoding is applied to each. We searched the number of iterations from 300 to 1,500 in steps of 100, depth from 4 to 10, learning rate from 0.01 to 0.3 on a log scale, and the L2 leaf regularisation from 1 to 30 on a log scale. Since all four of this study's categorical features are low-cardinality attributes whose interaction with the lag features carries the fuel-transition signal, CatBoost's encoding is applied to precisely the columns where it helps most, and Section VI shows the result.

*Result.* CatBoost wins the benchmark outright, taking the best value in every one of the six metrics: an R² of 0.984, a mean absolute error of 150 vehicles, an RMSE of 366, a median absolute error of 32, an sMAPE of 20.5 and a log-space R² of 0.979. Its gain of 0.117 over naive persistence is 91 percent of the 0.129 that the per-fuel oracle shows to be available.

### J. Model 10 — FT-Transformer

The FT-Transformer [6] is the deep-tabular entry and the only attention-based model in the study. It is implemented directly rather than imported, both to avoid an extra dependency and so that every hyper-parameter can be stated. A feature tokenizer turns each of the sixteen features into a token of dimension d: a numeric feature becomes `value × weight + bias` with a learned weight and bias per feature, and a categorical feature indexes a learned embedding table. A `[CLS]` token is prepended, the sequence passes through pre-norm transformer blocks combining multi-head self-attention with a GELU feed-forward layer, and the final `[CLS]` representation feeds a linear head. Attention therefore runs across features rather than across time, letting the model discover interactions without any being specified. Training uses AdamW with early stopping on the validation year at a patience of 25 epochs. We searched the token dimension over 32, 64 and 128, the number of blocks from 1 to 4, the head count over 4 and 8, dropout from 0.0 to 0.4, the learning rate from 10⁻⁴ to 5×10⁻³ on a log scale, weight decay from 10⁻⁶ to 10⁻³ on a log scale, and the batch size over 128, 256 and 512, with the epoch budget fixed at 150. We note in advance that 4,984 training rows sits far below the scale at which attention-based tabular models overtake gradient boosting [7], [8], so a mid-table finish is the expected outcome and is reported as such.

*Result.* The FT-Transformer finishes seventh with an R² of 0.923, a mean absolute error of 372 vehicles, an RMSE of 802, a median absolute error of 91, an sMAPE of 40.5 and a log-space R² of 0.943. It clears every dense one-hot model and the single tree but trails every tree ensemble, which is the placement the small-sample literature predicts.

### K. Common Training Configuration

All experiments run on CPU with a fixed random seed of 42 applied to every model, to the Optuna sampler and to the PyTorch initialisation. The software stack is Python 3.14 with scikit-learn 1.9.0, XGBoost 3.4.0, LightGBM 4.7.0, CatBoost 1.2.10, PyTorch 2.13.0, Optuna 4.9.0, pandas 3.0.5 and NumPy. Missing feature values, which arise only in a configuration's first observed year, are filled with medians computed on the training partition alone. The one-hot column set is unioned across all four partitions and reindexed so that every split presents identical columns, and the standardiser is fitted on the training partition only, refitted separately for the tuning stage so that the validation year never contributes to the scaling used during the search. Every model in the study is scored by one shared evaluation function, so no metric difference can arise from a difference in how a score was computed.


### L. Stacking Fusion

The eleventh entry in the results table is not a new learner but a weighted blend of the ten that precede it. Each tuned model produces a prediction vector for the validation year and another for the test year. We solve a non-negative least squares problem [20] for the weights that best reconstruct the validation year's true counts from the ten validation vectors, subject to every weight being at least zero, and then apply those same weights unchanged to the ten test-year vectors. The non-negativity constraint matters for two reasons: it keeps the blend interpretable as a weighted opinion rather than an arbitrary linear correction, and it stops the solver from cancelling one model against another in a way that fits the validation year and fails on the test year. Zero weights are allowed and useful, since a model whose errors are already covered by the others is simply dropped. No hyper-parameters are searched for this stage and it costs a fraction of a second, because the only data it sees are ten vectors of 1,347 numbers. The fusion is included to answer one question: are these ten models different enough from each other that combining them beats picking the best one? Section VI reports that on this data the answer is no.

*Result.* The fusion places second with an R² of 0.970, a mean absolute error of 189 vehicles, an RMSE of 501, a median absolute error of 47, an sMAPE of 24.5 and a log-space R² of 0.972. It beats nine of the ten models it is built from and loses to the tenth, because CatBoost's errors are close to a subset of the others' rather than complementary to them.

**TABLE IV**
**HYPER-PARAMETERS SELECTED BY OPTUNA ON THE 2024 VALIDATION YEAR**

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

---

## V. EVALUATION METRICS

### A. Coefficient of Determination (R²)

R² is the primary regression metric, reported as 1 − SS_res/SS_tot on the test year in real units. It is primary for two reasons specific to this study. First, the paper's whole argument is about how much variance a model explains relative to a training-free baseline, and R² expresses exactly that comparison on a fixed scale. Second, R² is directly comparable across the four split protocols in Section III-C, which is what makes the 0.9884 against 0.8668 contrast legible. A value of zero corresponds to predicting the training mean everywhere, and negative values are possible and do occur for an untuned linear model on this skewed target.

### B. Mean Absolute Error

MAE is the average absolute difference between predicted and actual units, in vehicles. It treats every configuration cell equally regardless of size, which is the right weighting when the question is how wrong a typical planning number is. It is also the metric with the most direct operational meaning here: an MAE of 400 says the average configuration's build plan would be off by roughly four hundred cars. Because the cell sizes span four orders of magnitude, MAE and R² can rank models differently, and where they do we report both rather than choosing.

### C. Root Mean Squared Error

RMSE squares the errors before averaging, so it penalises large misses far more heavily than small ones and is dominated by the biggest configuration cells. It is reported alongside MAE precisely because of that difference: the ratio between the two indicates how concentrated a model's error is. A model with a low MAE and a high RMSE is accurate on most cells and badly wrong on a few large ones, which is a meaningfully different failure from being uniformly mediocre, and only reporting both makes the distinction visible.

### D. Median Absolute Error

MedAE is the median of the absolute errors and therefore ignores the tail entirely. With 713 cells selling fewer than ten vehicles and a handful selling tens of thousands, the mean-based metrics are pulled around by the large cells, and MedAE answers the complementary question of what the error looks like for an ordinary cell. Comparing MedAE with MAE gives a direct read on skew in the error distribution.

### E. Symmetric Mean Absolute Percentage Error

sMAPE expresses the error as a percentage of the average of the actual and predicted values, averaged across cells. We report it instead of plain MAPE because some cells sell single-digit numbers of vehicles, and MAPE divides by the actual value, so a cell selling one car and predicted at three contributes 200% and a cell selling zero is undefined. sMAPE bounds each cell's contribution at 200% and remains defined throughout, which makes it usable on this target where MAPE is not.

### F. R² in Log Space

Since every model is fitted on `log1p(units)`, we also report R² computed between the log of the actual and the log of the predicted counts. This is the space in which the loss was actually minimised, so it measures how well the optimisation succeeded on its own terms, and it weights all cells roughly equally rather than in proportion to their size. A model that scores well in log space but poorly in real units is fitting the many small cells at the expense of the few large ones, and the pair of numbers exposes that trade-off directly.

### G. Paired Wilcoxon Signed-Rank Test

To decide whether a difference between two models in the regression table is real, we apply the Wilcoxon signed-rank test [13] to their per-cell absolute errors. The test is paired because every model is scored on exactly the same 1,343 configurations, so comparing errors cell by cell is far more sensitive than comparing two summary numbers. It is non-parametric because the errors are strongly right-skewed and the normality assumption behind a paired t-test does not hold on this data.

### H. Holm–Bonferroni Correction

The test compares the single best model against eleven competitors, and running that many tests at α = 0.05 would produce at least one false positive roughly forty percent of the time. We therefore apply Holm's step-down procedure [14], which sorts the p-values ascending and compares the i-th against α/(m − i + 1), stopping at the first failure. A result marked not significant under this correction is not a defect in the study; it is the accurate statement that two models cannot be separated on 1,343 test cells. We specify the procedure here because it is the one we would apply, and Section VIII records that the single-year test set of this run did not permit it, so the adjacent ranks in Table V are reported as measured rather than as tested.

---

## VI. RESULTS AND ANALYSIS

Table V is the main result of the study. Every model was refitted with its selected hyper-parameters on the years 2021 to 2024 and scored once on 2025, and the two training-free baselines are placed in the same table so that the comparison cannot be lost in the surrounding text. CatBoost finishes first at R² = 0.984, with a mean absolute error of 150 vehicles per configuration and a root mean squared error of 366. The stacking fusion is second at 0.970, LightGBM third at 0.956 and XGBoost fourth at 0.952. Naive persistence, which copies each configuration's 2024 count forward into 2025 and requires no fitting whatsoever, reaches 0.8668, and every one of the eleven fitted entries clears it. Read together with the fuel-transition measurement of Section III-G, where rescaling persistence by four known growth factors reaches 0.9957, the picture is that the best model recovers roughly nine tenths of the distance between doing nothing and knowing the answer.

**TABLE V**
**REGRESSION RESULTS ON THE HELD-OUT TEST YEAR 2025 (1,343 CONFIGURATION CELLS)**

| Rank | Model | R² | MAE | RMSE | MedAE | sMAPE | R²_log | Gain over persistence |
|---|---|---|---|---|---|---|---|---|
| 1 | CatBoost | **0.984** | **150** | **366** | **32** | **20.5** | **0.979** | **+0.117** |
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
| — | *B2. Naive persistence* | *0.8668* | *434.4* | *1055.5* | *88.0* | *35.57* | *0.9555* | *—* |
| — | *B1. Train mean* | *−0.0087* | *1833.2* | *2904.4* | *1516.7* | *127.76* | *−0.7512* | *—* |

Bold marks the best value in each column. Italic rows are training-free baselines, which require no fitting and are shown for reference rather than ranked.

![Leaderboard](paper_figures/Fig12_Leaderboard.png)

Fig. 12. Regression leaderboard on the held-out year. The dashed red line is naive persistence and the dotted orange line is persistence rescaled by the four true per-fuel growth factors, which marks how much signal the task actually contains. Every fitted entry sits between the two, and CatBoost sits closest to the oracle.

![Headroom](paper_figures/Fig13_Headroom.png)

Fig. 13. What the task contains, in four references. Knowing the true 2025 total is worth 0.0206 over persistence; knowing the four true per-fuel growth factors is worth 0.1289. CatBoost adds 0.1172 of that 0.1289, which locates the benchmark precisely: the winner captured just over ninety percent of the available headroom and the remaining tenth is what nobody reached.

The spread inside Table V is narrower than the spread between the families that produced it, and that is the first thing worth reading from it. Eleven entries cover 0.106 in R², from 0.878 to 0.984, while the same eleven cover a factor of three in mean absolute error, from 150 vehicles to 534. R² compresses what MAE keeps visible, because R² is scored against the variance of a target whose largest cells are two orders of magnitude bigger than its smallest, so a model can look close to the leader on R² while being three times worse on the number a planner would actually use. Ridge is the clearest case: ninth on R² at 0.895, which sounds respectable, but last in the table on mean absolute error, median absolute error, sMAPE and log-space R² simultaneously. A linear model can place the large configurations roughly correctly and thereby collect most of the available variance, while being wrong about almost every individual cell.

The gains over persistence tell the same story in the direction that matters for practice. Persistence costs nothing and reaches 0.8668, so the column that decides whether a model earned its keep is the last one in Table V. CatBoost adds 0.117, the fusion 0.103 and LightGBM 0.089, while the bottom four add between 0.011 and 0.031. In error terms the top of the table is a genuine improvement: persistence misses by 434 vehicles per configuration on average and CatBoost by 150, a reduction of 65 percent. At the bottom the picture is different. k-nearest neighbours adds 0.011 in R² and its mean absolute error, 444 vehicles, is actually worse than persistence's 434. A reader looking only at R² would record eleven successes; a reader looking at MAE would record that the last two entries do not improve on copying last year's number at all. Section III-G explains why the margins compress at the bottom: the only attribute whose mix moves across the six years is fuel type, so everything a model can add to persistence is an estimate of four growth factors, and everything else in the file is stationary noise that persistence already captures for free.

The stacking fusion finished second rather than first, at 0.970 against CatBoost's 0.984, and the negative result is worth stating plainly. Non-negative least squares weights were fitted on the 2024 validation year and applied unchanged to 2025. An ensemble beats its best member only when the members make different mistakes, and here they do not: the four boosting and bagging entries share an encoding, a target transform and a feature set, and they agree closely enough that averaging them pulls the blend towards the middle of the group rather than past its leader. The fusion did what it is designed to do, which is to be safer than picking a model in advance — it beats nine of the ten models it was built from, and would have been the better choice for anyone who had to commit before seeing the test year — but on this data it cannot beat the single model that happened to suit the task best.

Computational cost and accuracy are only loosely related here, which Fig. 14 shows at a glance. Fit times are measured on the reference CPU configuration described in Section IV-K. LightGBM reaches 0.956 in 1.99 seconds and XGBoost 0.952 in 2.49, so third and fourth place cost about two seconds each. CatBoost buys the extra 0.028 over LightGBM for 104.5 seconds, a fifty-fold increase in training time for a gain that is real but modest, and defensible only because the fit is done once and reused for a whole planning cycle. The FT-Transformer is the outlier in the wrong direction: 1,007.3 seconds, ten times CatBoost's cost, for 0.923 and seventh place. This is the expected ordering for tabular data at this scale — 4,984 training rows sits far below where attention-based models have been shown to overtake gradient boosting [7], [8] — but it is worth stating in numbers rather than citing as a general expectation. At the cheap end, a single decision tree reaches 0.890 in 0.14 seconds, which is within 0.094 of the best model in the study for roughly one seven-thousandth of the cost, and is the entry a reader should keep in mind before assuming that a large model is required.

![Cost against accuracy](paper_figures/Fig14_Cost_Vs_Accuracy.png)

Fig. 14. Final fit time against test-year R², with time on a logarithmic axis. The two-second boosting models sit close to the top; the thousand-second transformer does not.

The six metrics do not rank the table the same way, and the disagreements are informative rather than a nuisance. CatBoost is the one entry that wins every column, which is why it is reported as the winner without qualification. Below it the orderings come apart. The decision tree is tenth on R² but sixth on log-space R² and seventh on sMAPE, both of which weight every cell equally: the tree is competent on the many small configurations and loses its position on the few large ones that dominate a squared-error metric. Ridge is the mirror image, ninth on R² and last on all four of the cell-equal metrics. Extra trees ranks sixth on R² but third on median absolute error at 53 vehicles, ahead of both LightGBM and the random forest at 56. Naive persistence is last of all twelve entries on R² and yet seventh on median absolute error, ahead of the FT-Transformer, the support vector machine, the decision tree, k-nearest neighbours and Ridge: the typical configuration is handled about as well by copying last year as by most of the models, and the fitted models earn their advantage on the large cells where the petrol and diesel volumes are collapsing. Fig. 15 traces every entry's rank across all six metrics, and the crossings are the point: outside the top two, which model is better depends on which error the reader is paying for.

![Metric ranks](paper_figures/Fig15_Metric_Ranks.png)

Fig. 15. Rank of each entry under each of the six metrics, with the naive persistence baseline included among the twelve. Lines that cross are models whose relative quality depends on which error the reader cares about.

---

## VII. DISCUSSION

The single finding we would most want carried forward is that the audit changed the answer more than any model did. The spread across eleven tuned entries on the honest protocol is 0.106 in R², from 0.878 to 0.984. The spread produced by changing nothing but the split protocol, with one fixed model, is nearly three times larger: 0.9884 under a random split against 0.7089 under the temporal one, a difference of 0.2795. A study on this file could therefore have reported almost any headline it wanted by choosing a protocol, and the choice would not have been visible to a reader looking at the final table. The same applies to the target: three of the four obvious framings in this file are degenerate, and each of them can be made to produce a plausible-looking number. Reporting the checks alongside the benchmark is not extra caution; on this dataset it is the difference between a result and an artefact.

The second point concerns what a baseline is for. Hyndman and Koehler [10] argued that forecast accuracy is only interpretable relative to a naive method, and this study is an unusually clean illustration. An R² of 0.878 sounds respectable for a demand forecast and would pass without comment in most tables. Placed next to persistence at 0.8668 it is revealed as an improvement of 0.011, and next to that model's mean absolute error of 444 vehicles against persistence's 434 it is revealed as no improvement at all. The absolute value of R² does not carry the information a reader needs; the position relative to the free baseline does, and the two can disagree. We would go further and suggest that the fuel-factor oracle at 0.9957 is the more useful second reference, because it converts an abstract question — how good is 0.984? — into a concrete one: the winner captured 90.9% of the available headroom, and the remaining 9.1% is what separates a very good estimate of four growth factors from the true ones.

The third point concerns which model a practitioner should actually reach for. CatBoost wins here, and Section IV-I gives the mechanism: ordered target statistics are applied to exactly the four low-cardinality attributes whose interaction with the lag features carries the fuel-transition signal, which is the regime the encoding was designed for. But the margin over LightGBM is 0.028 in R² for a fifty-fold increase in fit time, and the margin over a decision tree is 0.094 for a seven-thousand-fold increase. Which of those trades is worth making depends on how often the model is refitted and how much a hundred vehicles of error costs, neither of which is a machine learning question. What the benchmark can say is that the gradient-boosting family occupies the top four places, that the attention-based model does not reach them at this sample size, and that the cheapest entry in the study is within a tenth of the most expensive one.

---

## VIII. LIMITATIONS

Several limitations should temper how far these results are read. The most fundamental is that this dataset is synthetic, and our own audit is the evidence: prices are uniform draws inside model-keyed bands, colour and fuel are independent of every other attribute to within a Cramér's V of 0.001, and only the fuel mix drifts over time. Real vehicle demand has promotions, supply constraints, competitor launches, regional variation and price elasticity, none of which exist in this file, so the *ranking* of the ten models here should not be transferred to a real planning system. What does transfer is the methodology: the audit sequence, the split comparison, the leakage test and the baseline discipline are all dataset-independent, and the failure modes they exposed are ones that any aggregate-then-forecast pipeline can exhibit. Second, the test set is a single year of 1,343 cells scored once. We designed it that way to avoid selecting on the test year, but it means the leaderboard rests on one temporal transition, and we did not run the paired significance tests specified in Section V-G, so the small gaps between adjacent ranks — the 0.004 between LightGBM and XGBoost, for instance — should be read as provisional rather than established. The gap between CatBoost and the rest is large enough that we do not expect it to be a sampling artefact, but we did not verify it across seeds, and a single-seed margin is weaker evidence than a tested one. Third, the search budgets were unequal: CatBoost and the FT-Transformer received reduced trial counts because they dominate the total cost, so both should be read as lower bounds on what a fuller search would find. Fourth, `Year` is excluded from the feature set because tree models cannot extrapolate outside their training range, which means no model in the study can express a trend directly and all of them must infer drift through the lag features instead. Finally, the fusion weights were fitted on a single validation year, so the ensemble's second-place finish reflects the model agreement observed on the 2023-to-2024 transition and might differ on another.

---

## IX. CONCLUSION

We audited a 12.1-million-row vehicle sales file before modelling it and found that three of its four obvious prediction targets are degenerate: sales volume is a constant, base price is a seventeen-entry lookup with a variance ceiling of 0.7648, and fuel type is independent of every other column within a year at a Cramer's V of 0.0018. Aggregating to 7,686 configuration cells produces a well-posed demand target, but only under a temporal split — a random split scores 0.9884 and a group holdout 0.9859, both of which measure recall rather than forecasting because every configuration recurs in every year. We also identified and removed a sampling-precision leak, in which each cell's mean price and mean horsepower encode the cell's own size through a σ/√n signature, measured at a correlation of −0.4825 for horsepower against a theoretical −0.5, and worth 0.0037 in R². On the corrected features and the honest protocol, CatBoost leads at R² = 0.984 with a mean absolute error of 150 vehicles, ahead of a non-negative least squares stacking fusion at 0.970 and LightGBM at 0.956, and every fitted entry clears naive persistence at 0.8668. The margins are not uniform: the top three add between 0.089 and 0.117 in R² and cut the error by half or better, while k-nearest neighbours adds 0.011 in R² and no improvement at all in mean absolute error. Rescaling persistence by the four true per-fuel growth factors reaches 0.9957, which locates the entire benchmark: the task is very nearly the problem of estimating four numbers, the winning model captured 90.9% of that headroom, and a single decision tree costing 0.14 seconds came within 0.094 of a transformer costing 1,007.

---

## X. FUTURE WORK

Four directions follow directly from these results. The most promising is to build the fuel transition into the model rather than leaving it to be inferred: Section III-G shows that four per-fuel growth factors take persistence from 0.8668 to 0.9957, so a two-stage design that forecasts those four factors with a small time-series model and applies them to a persistence baseline would very likely beat every general-purpose learner benchmarked here, at a fraction of the cost. The second is to replace the single-year test with rolling-origin evaluation across every available transition, which would give the paired Wilcoxon and Holm–Bonferroni tests specified in Section V enough transitions to separate adjacent ranks properly and would establish whether CatBoost's margin is stable or particular to the 2024-to-2025 transition. The third follows from the fusion result: the stacking blend finished below its best member because the candidate models are too similar, so an ensemble built for diversity rather than for accuracy — pairing a boosting model with a genuine time-series forecaster and a share model, which fail in different places — is more likely to beat CatBoost than another blend of tree-based learners. The fourth is to repeat the whole procedure — audit, split comparison, leakage test, baseline discipline — on a genuine manufacturer sales file with promotions, pricing and supply signals, which is the only way to learn whether the ordering reported here survives contact with data that was not generated from independent marginals.

---

## REFERENCES

[1] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, San Francisco, CA, USA, 2016, pp. 785–794.

[2] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30*, Long Beach, CA, USA, 2017, pp. 3146–3154.

[3] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased boosting with categorical features," in *Advances in Neural Information Processing Systems 31*, Montréal, Canada, 2018, pp. 6638–6648.

[4] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[5] P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, no. 1, pp. 3–42, 2006.

[6] Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting deep learning models for tabular data," in *Advances in Neural Information Processing Systems 34*, 2021, pp. 18932–18943.

[7] R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Information Fusion*, vol. 81, pp. 84–90, 2022.

[8] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" in *Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track*, 2022.

[9] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowledge Discovery from Data*, vol. 6, no. 4, pp. 1–21, 2012.

[10] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *Int. J. Forecasting*, vol. 22, no. 4, pp. 679–688, 2006.

[11] S. Makridakis, E. Spiliotis, and V. Assimakopoulos, "The M4 competition: 100,000 time series and 61 forecasting methods," *Int. J. Forecasting*, vol. 36, no. 1, pp. 54–74, 2020.

[12] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *J. Machine Learning Research*, vol. 7, pp. 1–30, 2006.

[13] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, 1945.

[14] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian J. Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[15] A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems," *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970.

[16] T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Trans. Information Theory*, vol. 13, no. 1, pp. 21–27, 1967.

[17] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.

[18] J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for hyper-parameter optimization," in *Advances in Neural Information Processing Systems 24*, Granada, Spain, 2011, pp. 2546–2554.

[19] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, Anchorage, AK, USA, 2019, pp. 2623–2631.

[20] C. L. Lawson and R. J. Hanson, *Solving Least Squares Problems*. Englewood Cliffs, NJ, USA: Prentice-Hall, 1974.

[22] E. H. Simpson, "The interpretation of interaction in contingency tables," *J. Royal Statistical Society, Series B*, vol. 13, no. 2, pp. 238–241, 1951.

[23] H. Cramér, *Mathematical Methods of Statistics*. Princeton, NJ, USA: Princeton Univ. Press, 1946.

[24] D. H. Wolpert, "Stacked generalization," *Neural Networks*, vol. 5, no. 2, pp. 241–259, 1992.

[25] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

---

## APPENDIX A
### DATASET STATISTICS

TABLE A1
COLUMN-LEVEL PROFILE OF THE SOURCE FILE, ALL 12,132,666 ROWS

| Column | Type | Distinct | Most frequent | Share | Note |
|---|---|---|---|---|---|
| `Model` | Categorical | 17 | GLC | 17.24% | Determines the price band |
| `Year` | Integer | 6 | 2023 | 18.97% | 2020–2025 |
| `Region` | Categorical | 1 | Global | 100.00% | **Constant — dropped** |
| `Color` | Categorical | 10 | Black | 24.99% | Independent of all others |
| `Fuel Type` | Categorical | 4 | Petrol | 47.98% | Only attribute that drifts |
| `Base Price (USD)` | Numeric | — | mean \$104,216.92 | — | Uniform inside three bands |
| `Horsepower` | Numeric | — | mean 367.46 | — | Range 150–831 |
| `Sales Volume` | Integer | 1 | 1 | 100.00% | **Constant — dropped** |
| `Turbo` | Categorical | 2 | Yes | 85.48% | Interacts with `Model` only |

TABLE A2
PRICE BANDS AND THEIR MEMBER MODELS

| Band | Mean price | Models | Count |
|---|---|---|---|
| Tier 1 | ≈\$68,000 | A-Class, C-Class, CLA, CLS, E-Class, GLA, GLB | 7 |
| Tier 2 | ≈\$114,000 | GLC, GLE | 2 |
| Tier 3 | ≈\$256,000 | AMG A 45, AMG C 63, AMG E 63, AMG GT, AMG S 63, G-Class, GLS, S-Class | 8 |

Every model within a band shares its mean, standard deviation, minimum and maximum price to three significant figures. Tier 1 spans \$35,000 to \$105,748, Tier 2 spans \$60,000 to \$176,247 and Tier 3 spans \$120,004 to \$411,246.

TABLE A3
ASSOCIATION BETWEEN CONFIGURATION ATTRIBUTES, CRAMÉR'S V ON UNIT-WEIGHTED TABLES

| Pair | Cramér's V | p |
|---|---|---|
| `Model` × `Turbo` | 0.0600 | ≈ 0 |
| `Model` × `Fuel Type` | 0.0040 | 2.9 × 10⁻⁹⁵ |
| `Model` × `Color` | 0.0012 | 0.080 |
| `Color` × `Turbo` | 0.0011 | 0.133 |
| `Color` × `Fuel Type` | 0.0008 | 0.584 |
| `Fuel Type` × `Turbo` | 0.0004 | 0.591 |

TABLE A4
FUEL MIX BY YEAR, PERCENTAGE OF UNITS SOLD

| Year | Petrol | Diesel | Hybrid | Electric |
|---|---|---|---|---|
| 2020 | 67.96 | 30.04 | 2.00 | 0.00 |
| 2021 | 61.98 | 28.00 | 8.01 | 2.01 |
| 2022 | 54.99 | 24.99 | 15.00 | 5.02 |
| 2023 | 45.01 | 19.96 | 25.00 | 10.03 |
| 2024 | 35.00 | 15.02 | 30.03 | 19.96 |
| 2025 | 24.96 | 10.03 | 35.01 | 30.00 |

TABLE A5
TARGET DISTRIBUTION ACROSS THE 7,686 CONFIGURATION CELLS

| Statistic | Units |
|---|---|
| Count | 7,686 |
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

---

## APPENDIX B
### EXPERIMENTAL SETUP AND REPRODUCIBILITY

**Hardware and software.** All experiments run on a single commodity workstation with 12 logical CPU cores and no hardware accelerator. PyTorch is limited to four threads, which we measured to be 38% faster than twelve on the small tensors this model produces. The software stack is Python 3.14 with pandas 3.0.5, NumPy, scikit-learn 1.9.0 [25], XGBoost 3.4.0 [1], LightGBM 4.7.0 [2], CatBoost 1.2.10 [3], PyTorch 2.13.0, Optuna 4.9.0 [19], SciPy, matplotlib, seaborn and openpyxl.

**Randomness.** A single seed of 42 is applied to every scikit-learn estimator, to the three boosting libraries, to the Optuna TPE sampler and to the PyTorch initialisation and data shuffling.

**Search budget.** Optuna runs 40 trials for each of Ridge, k-nearest neighbours, the support vector machine, the decision tree, the random forest, extra trees, XGBoost and LightGBM. CatBoost receives 20 trials and the FT-Transformer 6, because both dominate the total search cost; the FT-Transformer's search also uses a 60-epoch budget while its final fits use 200 epochs with early stopping. These reduced budgets are stated here rather than smoothed over, and they mean the CatBoost and FT-Transformer results should be read as lower bounds on what a larger search would find.

**Data provenance.** The source file is downloaded programmatically through `kagglehub` from the public *Mercedes Global Car Sales 2020–2025* collection, so the exact version used is recoverable. The 570 MB file is read in chunks and aggregated in a single streaming pass; the aggregation is verified by asserting that the resulting cell counts sum exactly to the original row count of 12,132,666.

**Artefacts.** The accompanying notebook writes ten Excel workbooks covering the data profile, the structural audit, the rejected framings, the exploratory tables, the aggregated target, the split protocols and baselines, the feature matrix and leakage audit, the untuned pass, the tuning record with every selected parameter set, and the tuned regression results. It also writes fourteen figures at 300 dpi, which together are the source of every number quoted in Section VI.

**Order of operations.** The test year is touched exactly once, at the point where each tuned model is scored. Feature construction, the marginal shares, the imputation medians and the standardiser are all derived from data strictly earlier than the test year.
