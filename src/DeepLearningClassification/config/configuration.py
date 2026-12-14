from pathlib import Path
from src.DeepLearningClassification.constant import CONFIG_FILE_PATH, PARAMS_FILE_PATH, SCHEMA_FILE_PATH
from src.DeepLearningClassification.utils.utils import read_yaml_file, create_directories
from src.DeepLearningClassification.entity.config_entity import DataIngestionConfig



class ConfigurationManager:
    def __init__(
                self, 
                config_filepath:Path = CONFIG_FILE_PATH, 
                params_filepath:Path = PARAMS_FILE_PATH, 
                schema_filepath:Path = SCHEMA_FILE_PATH
            ):
        self.config = read_yaml_file(config_filepath)
        self.params = read_yaml_file(params_filepath)
        self.schema = read_yaml_file(schema_filepath)
        
        create_directories([self.config["artifacts_root"]])
        
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config["data_ingestion"]
        
        create_directories([config["root_dir"]])
        
        data_ingestion_config = DataIngestionConfig(
            root_dir=Path(config["root_dir"]),
            dataset=Path(config["dataset"]),
            store_data=Path(config["store_data"])
        )
        
        return data_ingestion_config
        