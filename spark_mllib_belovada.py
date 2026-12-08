from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import RegressionEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

spark = SparkSession.builder.master(
    "local[2]").appName("SparkMLlib").getOrCreate()


def split_data(df, label=None):
    if label is None:
        window = Window.orderBy(F.rand(42))
        ranked = df.withColumn("row", F.row_number().over(window))
        limit = round(df.count() * 0.7)
        return ranked.filter(F.col("row") <= limit).drop("row"), ranked.filter(F.col("row") > limit).drop("row")
    window = Window.partitionBy(label).orderBy(F.rand(42))
    ranked = df.withColumn("row", F.row_number().over(window))
    counts = df.groupBy(label).count()
    ranked = ranked.join(counts, label).withColumn("limit", F.when(F.col(
        label) == 0, F.floor(F.col("count") * 0.7)).otherwise(F.ceil(F.col("count") * 0.7)))
    return ranked.filter(F.col("row") <= F.col("limit")).drop("row", "count", "limit"), ranked.filter(F.col("row") > F.col("limit")).drop("row", "count", "limit")


# Задание 1
print("Задание 1")
data = [
    (1, "Toyota", 2015, 12000, 1.6),
    (2, "Ford", 2018, 45000, 2.0),
    (3, "Toyota", 2020, 80000, 2.5),
    (4, "Nissan", 2012, 8000, 1.5),
    (5, "Ford", 2019, 50000, 2.0),
    (6, "BMW", 2021, 150000, 3.0),
    (7, "Nissan", 2016, 20000, 1.6),
]
columns = ['id', 'brand', 'year', 'price', 'engine_vol']
df_cars = spark.createDataFrame(data, columns)

indexer = StringIndexer(inputCol="brand", outputCol="brand_idx")
df_cars = indexer.fit(df_cars).transform(df_cars)
assembler = VectorAssembler(
    inputCols=["brand_idx", "year", "engine_vol"], outputCol="raw_features")
df_cars = assembler.transform(df_cars)
scaler = StandardScaler(inputCol="raw_features",
                        outputCol="scaled_features", withStd=True, withMean=True)
result = scaler.fit(df_cars).transform(df_cars)
result.select("id", "price", "scaled_features").show(truncate=False)

# Задание 2
print("Задание 2")
data = [
    (1, 2010, 150000, 1.6, 5000),
    (2, 2015, 80000, 2.0, 12000),
    (3, 2018, 40000, 1.5, 18000),
    (4, 2020, 15000, 2.5, 30000),
    (5, 2012, 120000, 1.6, 7500),
    (6, 2022, 5000, 3.0, 50000),
    (7, 2016, 60000, 2.0, 15000),
    (8, 2019, 30000, 2.5, 25000),
]
columns = ['id', 'year', 'mileage', 'engine_vol', 'price']
df_reg = spark.createDataFrame(data, columns)

train_df, test_df = split_data(df_reg)
assembler = VectorAssembler(
    inputCols=["year", "mileage", "engine_vol"], outputCol="features")
train_df = assembler.transform(train_df)
test_df = assembler.transform(test_df)
model = LinearRegression(labelCol="price").fit(train_df)
print("Коэффициенты:", model.coefficients)
print("Смещение:", model.intercept)
predictions = model.transform(test_df)
predictions.select("id", "price", "prediction").show()
evaluator = RegressionEvaluator(labelCol="price", metricName="r2")
print("R2:", evaluator.evaluate(predictions))

# Задание 3
print("Задание 3")
data = [
    (1, 50000, 700, "Employed", 1),
    (2, 20000, 600, "Unemployed", 0),
    (3, 80000, 750, "Employed", 1),
    (4, 30000, 620, "Employed", 0),
    (5, 120000, 800, "Employed", 1),
    (6, 15000, 550, "Unemployed", 0),
    (7, 45000, 680, "Employed", 1),
    (8, 25000, 590, "Unemployed", 0),
    (9, 60000, 720, "Employed", 1),
    (10, 35000, 640, "Employed", 0),
]
columns = ['client_id', 'income', 'credit_score', 'status', 'approved']
df_credit = spark.createDataFrame(data, columns)

train_df, test_df = split_data(df_credit, "approved")
indexer = StringIndexer(
    inputCol="status", outputCol="status_idx", handleInvalid="keep")
assembler = VectorAssembler(
    inputCols=["income", "credit_score", "status_idx"], outputCol="features")
lr = LogisticRegression(labelCol="approved", maxIter=10)
pipeline = Pipeline(stages=[indexer, assembler, lr])
model = pipeline.fit(train_df)
predictions = model.transform(test_df)
predictions.select("client_id", "approved", "probability",
                   "prediction").show(truncate=False)
evaluator = BinaryClassificationEvaluator(
    labelCol="approved", metricName="areaUnderROC")
print("ROC AUC:", evaluator.evaluate(predictions))

# Задание 4
print("Задание 4")
data = [
    (1, 7.4, 0.70, 0.0, 9.4, 0),
    (2, 7.8, 0.88, 0.0, 9.8, 0),
    (3, 7.8, 0.76, 0.04, 9.8, 1),
    (4, 11.2, 0.28, 0.56, 9.8, 1),
    (5, 7.4, 0.70, 0.0, 9.4, 0),
    (6, 7.4, 0.66, 0.0, 9.4, 0),
    (7, 7.9, 0.60, 0.06, 9.4, 1),
    (8, 7.3, 0.65, 0.0, 10.0, 1),
    (9, 7.8, 0.58, 0.02, 9.5, 1),
    (10, 7.5, 0.50, 0.36, 10.5, 1),
    (11, 6.7, 0.58, 0.08, 9.2, 0),
    (12, 7.5, 0.50, 0.36, 10.5, 1),
]
columns = ['id', 'acidity', 'volatile_acidity',
           'citric_acid', 'alcohol', 'quality']
df_wine = spark.createDataFrame(data, columns)

train_df, test_df = split_data(df_wine, "quality")
assembler = VectorAssembler(inputCols=[
                            "acidity", "volatile_acidity", "citric_acid", "alcohol"], outputCol="features")
train_df = assembler.transform(train_df)
test_df = assembler.transform(test_df)
rf = RandomForestClassifier(labelCol="quality", seed=42)
grid = ParamGridBuilder().addGrid(
    rf.maxDepth, [2, 4]).addGrid(rf.numTrees, [5, 10]).build()
evaluator = BinaryClassificationEvaluator(
    labelCol="quality", metricName="areaUnderROC")
# Распределение каждого класса по двум блокам
window = Window.partitionBy("quality").orderBy(F.rand(42))
train_df = train_df.withColumn(
    "fold", ((F.row_number().over(window) - 1) % 2).cast("int"))
cv = CrossValidator(estimator=rf, estimatorParamMaps=grid,
                    evaluator=evaluator, numFolds=2, seed=42, foldCol="fold")
cv_model = cv.fit(train_df)
best_model = cv_model.bestModel
print("Количество деревьев:", best_model.getNumTrees)
print("Глубина:", best_model.getOrDefault("maxDepth"))
predictions = best_model.transform(test_df)
print("ROC AUC:", evaluator.evaluate(predictions))

# Задание 5
print("Задание 5")
data = [
    (1, 45, "Month-to-month", 75.5, 1),
    (2, 60, "One year", 105.2, 0),
    (3, 22, "Month-to-month", 55.0, 1),
    (4, 30, "Two year", 20.5, 0),
    (5, 55, "One year", 90.0, 0),
    (6, 40, "Month-to-month", 85.5, 1),
    (7, 28, "Two year", 25.0, 0),
    (8, 65, "Month-to-month", 100.5, 1),
    (9, 50, "One year", 60.5, 0),
    (10, 35, "Two year", 30.0, 0),
    (11, 42, "Month-to-month", 80.0, 1),
    (12, 58, "One year", 95.0, 0),
    (13, 25, "Month-to-month", 50.0, 1),
    (14, 32, "Two year", 22.5, 0),
    (15, 52, "One year", 88.0, 0),
    (16, 38, "Month-to-month", 82.0, 1),
    (17, 29, "Two year", 26.0, 0),
    (18, 62, "Month-to-month", 98.0, 1),
    (19, 48, "One year", 65.0, 0),
    (20, 36, "Two year", 32.0, 0),
]
columns = ['client_id', 'age', 'contract_type', 'monthly_charges', 'churn']
df_churn = spark.createDataFrame(data, columns)

train_df, test_df = split_data(df_churn, "churn")
indexer = StringIndexer(inputCol="contract_type",
                        outputCol="contract_idx", handleInvalid="keep")
assembler = VectorAssembler(
    inputCols=["age", "contract_idx", "monthly_charges"], outputCol="features")
gbt = GBTClassifier(labelCol="churn", maxIter=10, seed=42)
pipeline = Pipeline(stages=[indexer, assembler, gbt])
model = pipeline.fit(train_df)
predictions = model.transform(test_df)
predictions.select("client_id", "probability",
                   "prediction").show(truncate=False)
evaluator = BinaryClassificationEvaluator(
    labelCol="churn", metricName="areaUnderROC")
print("ROC AUC:", evaluator.evaluate(predictions))

spark.stop()
