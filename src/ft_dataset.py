import pandas as pd
from datasets import Dataset

def load_qa_csv(path: str):
    df = pd.read_csv(path)
    assert set(['question','answer']).issubset(df.columns), "CSV must have columns: question, answer"
    return df

def to_hf_dataset(df: 'pd.DataFrame'):
    return Dataset.from_pandas(df[['question','answer']])
