"""
sagemaker_launch.py
---------------------
Production deployment path for the tenant risk model. This is NOT executed
as part of the local demo (it requires a real AWS account, an execution
role, and S3 buckets) - it documents exactly how src/train_model.py would be
launched as a real SageMaker training job and deployed to a real-time
inference endpoint, since that script was written script-mode-compatible
from the start (reads SM_CHANNEL_TRAIN / SM_MODEL_DIR, takes hyperparameters
as CLI args).

Run with: python src/sagemaker_launch.py --role-arn <execution-role-arn>
"""
import argparse

from sagemaker.sklearn.estimator import SKLearn
from sagemaker.s3 import S3Uploader
from sagemaker.session import Session


def launch_training_job(role_arn: str, bucket: str, region: str = "us-east-1"):
    session = Session()

    train_s3_uri = S3Uploader.upload("data/train.csv", f"s3://{bucket}/tenant-shield/train")
    test_s3_uri = S3Uploader.upload("data/test.csv", f"s3://{bucket}/tenant-shield/test")

    estimator = SKLearn(
        entry_point="train_model.py",
        source_dir="src",
        role=role_arn,
        instance_type="ml.m5.large",
        instance_count=1,
        framework_version="1.2-1",
        py_version="py3",
        hyperparameters={
            "n-estimators": 150,
            "max-depth": 4,
            "learning-rate": 0.08,
            "scale-pos-weight": 2.3,
        },
        base_job_name="tenant-shield-risk-model",
        sagemaker_session=session,
    )

    estimator.fit({
        "train": train_s3_uri.rsplit("/", 1)[0],
        "test": test_s3_uri.rsplit("/", 1)[0],
    })
    return estimator


def deploy_endpoint(estimator, endpoint_name: str = "tenant-shield-risk-endpoint"):
    predictor = estimator.deploy(
        initial_instance_count=1,
        instance_type="ml.t2.medium",
        endpoint_name=endpoint_name,
    )
    return predictor


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--bucket", required=True, help="S3 bucket for training data and artifacts")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--deploy", action="store_true", help="Also deploy a real-time endpoint after training")
    args = parser.parse_args()

    est = launch_training_job(args.role_arn, args.bucket, args.region)
    if args.deploy:
        deploy_endpoint(est)
