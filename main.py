from src.DeepLearningClassification.logging.logger import logger
from src.DeepLearningClassification.pipeline.dataingestion_pipeline import DataIngestionPipeline


STAGE_NAME = "Data Ingestion Stage"

if __name__=="__main__":
    try:
        logger.info(f">>>>> stage {STAGE_NAME} started <<<<<")
        obj = DataIngestionPipeline()
        obj.initiate_data_ingestion()
        logger.info(f">>>>> stage {STAGE_NAME} completed <<<<<\n\nx==========x")
    except Exception as e:
            
        logger.exception(e)
        raise e