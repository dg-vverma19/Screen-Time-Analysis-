# Screen Time Analysis

**Vivaan Verma · University of Washington · CSE 163**

How does daily screen time vary across age groups, and how well can age alone predict a person's screen time?

I analyzed 200 survey responses using Python. I used Plotly to explore how screen time varied with self-reported productivity, attention span and education level, then trained an ordinal logistic regression model to predict screen time from age group.

## Findings

- **102 of 200 respondents (51%)** reported 4–6 or 6–8 hours of daily screen time.
- **126 respondents (63%)** were 18–24 years old. Only six were 45 or older, so estimates for the oldest group are less reliable.
- **The model missed by 1.10 screen time brackets on average** across 40 held-out responses. A prediction of 4–6 hours for someone who reported 6–8 hours counts as an error of one bracket.

The survey captures associations. It cannot establish whether screen time causes changes in productivity or attention.

## Explore the results

Open the HTML files in a browser after downloading the project. The three interactive charts show respondent counts. The probability table shows model estimates for each age group.

| Output | What it shows |
| --- | --- |
| [Productivity](screen_time_to_productivity.html) | Reported productivity levels within each screen time bracket |
| [Attention span](screen_time_to_attention_span.html) | Reported attention spans across screen time brackets |
| [Education](screen_time_to_education_level.html) | Education levels within each screen time bracket |
| [Predicted probabilities](probability_of_screen_time.html) | Estimated probability of each of six screen time brackets for each age group |

## Method

[Exploratory analysis](eda.py) summarizes survey responses and generates the three Plotly charts. [Model training and evaluation](age_group_screen_time.py) uses the natural order of the six screen time brackets, from under two hours to over ten. I encoded five age groups in ascending order and fitted an ordinal logistic regression model using `mord.LogisticAT`. I used 160 responses for training and 40 for testing, with a random seed of 42.

## Run locally

With Python installed, open a terminal in the folder containing [data.csv](data.csv) and run the following commands.

```bash
python -m pip install pandas plotly scikit-learn mord
python eda.py
python age_group_screen_time.py
```

The scripts regenerate the HTML results in the current folder. The model prints predicted brackets as codes from 0 (lowest) to 5 (highest).

## Run the original checks

```bash
python eda_test.py
python age_screen_time_test.py
```

[Chart checks](eda_test.py) use a small sample defined in the script to generate three test charts. On the full dataset, check that all three printed count comparisons are `True`. [Model checks](age_screen_time_test.py) verify category mappings, coverage of all six classes and probability totals.

## Data source

[Screen Time Data, Productivity and Attention Span](https://www.kaggle.com/datasets/muhammadalirazazaidi/screen-time-data-productivity-and-attentionspan) on Kaggle.
