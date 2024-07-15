# 🔍 Adaptive Frequent Itemset Mining using Dynamic Support Threshold

This project implements an adaptive frequent itemset mining algorithm that dynamically adjusts the minimum support threshold using statistical properties of itemset support distributions. Unlike traditional frequent pattern mining approaches that rely on a fixed support threshold, this method adapts automatically to the dataset characteristics, improving pattern discovery and filtering efficiency.

The project also supports automatic downloading and processing of benchmark datasets such as Retail, Kosarak, and T10I4D100K.

---

## 🎯 Objective

The main goals of this project are:

- Discover frequent itemsets from transactional datasets
- Dynamically adjust minimum support threshold using statistical measures
- Improve pattern discovery compared to fixed-threshold approaches
- Automatically download and process benchmark datasets
- Generate association rules from discovered frequent patterns
- Evaluate adaptive frequent itemset mining performance

---

## 🧠 Key Innovation: Adaptive Support Threshold

Traditional frequent itemset mining uses a fixed support threshold, which can:

- Miss important patterns if threshold is too high
- Generate too many insignificant patterns if threshold is too low

This project introduces an adaptive threshold based on:

- Mean and standard deviation (for symmetric distributions)
- Median and interquartile range (IQR) (for skewed distributions)
- Skewness analysis to automatically choose appropriate method

This allows dynamic and data-driven threshold selection.

---

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- SciPy
- MLxtend
- FP-Growth Algorithm
- Association Rule Mining

---

## 📂 Supported Datasets

The script can automatically download and use benchmark datasets:

- Retail dataset
- Kosarak dataset
- T10I4D100K dataset

Datasets are downloaded from the FIMI repository and stored locally.

You can also use your own dataset in the format:

```
1 5 10
2 8
3 5 9 12
```

Each line represents a transaction with item identifiers.

---

## 🚀 Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/archana-ovgu/Adaptive-Frequent-Mining.git
cd Adaptive-Frequent-Mining
```

### Step 2: Create virtual environment

```bash
python -m venv venv
```

### Step 3: Activate environment

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Option 1: Automatically download and run Retail dataset

```bash
python adaptive_pattern_mining.py --dataset retail
```

### Option 2: Use Kosarak dataset

```bash
python adaptive_pattern_mining.py --dataset kosarak
```

### Option 3: Use T10I4D100K dataset

```bash
python adaptive_pattern_mining.py --dataset T10I4D100K
```

### Option 4: Use your own dataset

```bash
python adaptive_pattern_mining.py --file_path path/to/your_dataset.txt
```

---

## 📊 Output

The script produces:

- Frequent itemsets at multiple levels
- Adaptive minimum support thresholds
- Filtered frequent patterns
- Association rules (optional)
- Execution time analysis

Example output:

```
[info] max itemset size (level): 4
[level 1] candidates: 16470
[threshold] using median
[level 1] kept: 3200
[done] result frequent itemsets: 4500
[done] time taken: 12.5 seconds
```

---

## 📁 Project Structure

```
Adaptive-Frequent-Mining/
│
├── adaptive_pattern_mining.py
├── requirements.txt
├── README.md
├── data/
└── research_paper/
```

---

## 📄 Research Paper

This project was developed as part of an academic research project.

**Title:** Adaptive Frequent Itemset Mining using Dynamic Support Threshold  
**Type:** Unpublished Academic Research Paper  

The paper presents a novel adaptive threshold mechanism using statistical measures to improve frequent itemset mining performance.

---

## 📈 Key Features

- Adaptive support threshold selection
- Automatic dataset download and extraction
- Efficient frequent pattern mining using FP-Growth
- Association rule generation
- Works with large-scale benchmark datasets
- Fully automated pipeline

---

## 🧪 Use Cases

- Market basket analysis
- Recommendation systems
- Pattern mining research
- Customer behavior analysis
- Transactional data mining

---

## 📊 Advantages over Traditional Methods

| Traditional Method | Adaptive Method |
|-------------------|----------------|
| Fixed support threshold | Dynamic threshold |
| Manual tuning required | Automatic threshold selection |
| Less flexible | Data-driven approach |
| May miss patterns | Improved pattern discovery |

---

## 📜 Summary

This project enhances traditional frequent itemset mining by introducing adaptive support thresholding based on statistical analysis. This improves pattern discovery quality and efficiency, especially for large and complex transactional datasets.

