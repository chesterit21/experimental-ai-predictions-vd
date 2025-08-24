# src/data_ingestion.py
import pandas as pd
import json
import os
import numpy as np
import joblib
from typing import List, Dict, Any, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from urllib.parse import quote_plus
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataIngestion:
    """Handles all data ingestion and preprocessing operations."""
    
    def __init__(self, config):
        self.config = config
        self.scaler = None
        self.feature_keys = None
        
    def _get_db_params(self, connection_string: str) -> Dict[str, str]:
        """Parse connection string and prepare parameters."""
        conn_params = {}
        for part in connection_string.split(';'):
            if '=' in part:
                k, v = part.split('=', 1)
                conn_params[k.strip().lower()] = v.strip()
        
        return {
            'server': conn_params.get('server', '172.17.0.2'),
            'port': conn_params.get('port', '1433'),
            'user': conn_params.get('uid', conn_params.get('user', 'sa')),
            'password': conn_params.get('pwd', conn_params.get('password', '<YourStrong@Password123>')),
            'database': conn_params.get('database', 'GamesMatrix')
        }
    
    def _get_sqlalchemy_engine(self, connection_string: str):
        """Create SQLAlchemy engine from connection string."""
        db_params = self._get_db_params(connection_string)    
        encoded_password = quote_plus(db_params['password'])
        
        conn_url = (
            f"mssql+pymssql://{db_params['user']}:{encoded_password}@"
            f"{db_params['server']}:{db_params['port']}/{db_params['database']}"
        )
        return create_engine(conn_url)
    
    def fetch_data_from_sql_server(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """Fetch data from SQL Server using SQLAlchemy."""
        try:
            engine = self._get_sqlalchemy_engine(self.config.sql_connection_string)
            with engine.connect() as connection:
                df = pd.read_sql(text(query), connection, params=params)
            logger.info(f"Successfully fetched {len(df)} rows from database")
            return df
        except SQLAlchemyError as e:
            logger.error(f"Database error while fetching data: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during data fetching: {e}")
            raise
    
    def save_predictions_to_db(self, game_code: str, predictions: List[str]):
        """Save final prediction results to AINumberGame table."""
        the_number_json = json.dumps(sorted(predictions))
        try:
            engine = self._get_sqlalchemy_engine(self.config.sql_connection_string)
            with engine.connect() as connection:
                with connection.begin() as transaction:
                    try:
                        # Delete existing predictions
                        del_stmt = text("DELETE FROM AINumberGame WHERE GameCode = :game_code")
                        connection.execute(del_stmt, {"game_code": game_code})
                        
                        # Insert new predictions
                        ins_stmt = text("INSERT INTO AINumberGame (GameCode, TheNumber) VALUES (:game_code, :the_number)")
                        connection.execute(ins_stmt, {"game_code": game_code, "the_number": the_number_json})
                        
                        transaction.commit()
                        logger.info(f"New predictions for GameCode '{game_code}' successfully saved to database.")
                    except Exception as e:
                        logger.error(f"Failed to save predictions, transaction rolled back: {e}")
                        transaction.rollback()
                        raise
        except SQLAlchemyError as e:
            logger.error(f"Database error while saving predictions: {e}")
            raise
    
    def preprocess_data_for_embedding(self, df: pd.DataFrame, chunk_size: int, overlap: int) -> List[Dict]:
        """Preprocess data and convert it into chunks for embedding."""
        try:
            df_processed = df.copy()
            
            # Handle date/time processing
            if 'DateResultInGame' in df_processed.columns:
                cleaned_date_str = df_processed['DateResultInGame'].astype(str).str.replace(r'^\w+,\s*', '', regex=True)
                df_processed['Periode_DT'] = pd.to_datetime(cleaned_date_str, format='%d %b %Y', errors='coerce')
            elif 'Periode' in df_processed.columns:
                df_processed['Periode_DT'] = pd.to_datetime(df_processed['Periode'], unit='s', errors='coerce')
            else:
                raise ValueError("DataFrame must have either 'DateResultInGame' or 'Periode' column.")
            
            df_processed.dropna(subset=['Periode_DT'], inplace=True)
            df_processed.sort_values(by='Periode_DT', inplace=True)
            df_processed.reset_index(drop=True, inplace=True)
            
            # Extract temporal features
            df_processed['hour'] = df_processed['Periode_DT'].dt.hour
            df_processed['day_of_week'] = df_processed['Periode_DT'].dt.dayofweek
            df_processed['month'] = df_processed['Periode_DT'].dt.month
            df_processed['year'] = df_processed['Periode_DT'].dt.year
            
            # Handle LogResult column
            if 'LogResult' in df_processed.columns:
                imputer_str = SimpleImputer(strategy='most_frequent')
                df_processed[['LogResult']] = imputer_str.fit_transform(df_processed[['LogResult']])
                df_processed['LogResult'] = df_processed['LogResult'].astype(str)
                
                # Extract parts of LogResult
                df_processed['log_result_front'] = pd.to_numeric(df_processed['LogResult'].str[0:2], errors='coerce')
                df_processed['log_result_mid'] = pd.to_numeric(df_processed['LogResult'].str[1:3], errors='coerce')
                df_processed['log_result_back'] = pd.to_numeric(df_processed['LogResult'].str[2:4], errors='coerce')
                
                # Fill NaN values
                categorical_cols = ['log_result_front', 'log_result_mid', 'log_result_back']
                for col in categorical_cols:
                    df_processed[col] = df_processed[col].fillna(-1)
            
            # Handle numerical columns
            numerical_cols = ['As', 'Kop', 'Kepala', 'Ekor', 'Id']
            imputer_num = SimpleImputer(strategy='mean')
            df_processed[numerical_cols] = imputer_num.fit_transform(df_processed[numerical_cols])
            
            # Scale numerical features
            if self.scaler is None:
                self.scaler = MinMaxScaler()
                df_processed[numerical_cols] = self.scaler.fit_transform(df_processed[numerical_cols])
                joblib.dump(self.scaler, self.config.scaler_path)
            else:
                df_processed[numerical_cols] = self.scaler.transform(df_processed[numerical_cols])
            
            # Prepare features for training
            columns_to_drop = ['GameCode', 'LogResult', 'DateResultInGame', 'Periode', 'Periode_DT']
            features_df = df_processed.drop(columns=[col for col in columns_to_drop if col in df_processed.columns])
            
            # Save feature keys
            if self.feature_keys is None:
                self.feature_keys = sorted(list(features_df.columns))
                with open(self.config.feature_keys_path, 'w') as f:
                    json.dump(self.feature_keys, f)
            
            # Create chunks for embedding
            processed_chunks = []
            step_size = chunk_size - overlap
            
            for i in range(0, len(features_df) - chunk_size + 1, step_size):
                chunk_data_sequence = features_df.iloc[i:i + chunk_size].to_dict(orient='records')
                document = {
                    "chunk_id": f"chunk_{i}_{i + chunk_size - 1}",
                    "features_sequence": chunk_data_sequence
                }
                processed_chunks.append(document)
            
            logger.info(f"Created {len(processed_chunks)} chunks from {len(features_df)} rows of data")
            return processed_chunks
            
        except Exception as e:
            logger.error(f"Error during data preprocessing: {e}")
            raise
    
    def save_documents_to_folder(self, documents: List[Dict], output_dir: str):
        """Save processed documents to folder as JSON files."""
        os.makedirs(output_dir, exist_ok=True)
        try:
            for doc in documents:
                file_path = os.path.join(output_dir, f"{doc['chunk_id']}.json")
                with open(file_path, 'w') as f:
                    json.dump(doc, f, indent=4)
            logger.info(f"Saved {len(documents)} documents to {output_dir}")
        except IOError as e:
            logger.error(f"I/O error while saving documents: {e}")
            raise