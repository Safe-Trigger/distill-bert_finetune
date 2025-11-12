
import pandas as pd
from sklearn.model_selection import train_test_split

def create_dataset():
    
    xls = pd.ExcelFile('dataset/dataset_10000_cleaned.xlsx')

    
    sheet_names = xls.sheet_names

    
    df_list = []

    
    for sheet_name in sheet_names:
        
        df = pd.read_excel(xls, sheet_name=sheet_name)
        
        
        if 'Original' in df.columns and 'Need Anonymization' in df.columns:
            
            df_filtered = df[['Original', 'Need Anonymization']]
            
            
            df_list.append(df_filtered)


    combined_df = pd.concat(df_list, ignore_index=True)
    combined_df = combined_df.dropna(subset=['Original', 'Need Anonymization'])
    combined_df = combined_df.rename(columns={'Original': 'text', 'Need Anonymization': 'label'})
    
    combined_df['label'] = combined_df['label'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    train_df, val_df = train_test_split(combined_df, test_size=0.2, random_state=42)
    
    train_df.to_csv('train.csv', index=False)
    val_df.to_csv('val.csv', index=False)

if __name__ == "__main__":
    create_dataset()
