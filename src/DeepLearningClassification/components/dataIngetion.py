import os
import shutil
import sys
import pandas as pd
from src.DeepLearningClassification.logging.logger import logger
from src.DeepLearningClassification.exception.exceptions import CustomeException
from src.DeepLearningClassification.entity.config_entity import DataIngestionConfig
from src.DeepLearningClassification.utils.utils import create_directories


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        try:
            logger.info(f"{'>>' * 20} Data Ingestion {'<<' * 20}")
            self.config = config
        except Exception as e:
            raise CustomeException(e, sys) from e

    def initiate_data_ingestion(self):
        try:
            logger.info(f"Exporting collection data as pandas dataframe")
            df = pd.read_csv(self.config.dataset)
            logger.info(f"Exporting collection data as pandas dataframe completed")

            store_file_path = self.config.root_dir / self.config.store_data
            create_directories([store_file_path.parent])
            logger.info(f"Storing data at: {store_file_path}")
            df.to_csv(store_file_path, index=False)

            logger.info(f"Data ingestion completed successfully.")

        except Exception as e:
            raise CustomeException(e, sys) from e
