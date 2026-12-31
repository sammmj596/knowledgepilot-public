"""Provision Moto storage/queues and configure the ignored local .env."""
from pathlib import Path
import json
import boto3
from dotenv import set_key

endpoint = 'http://127.0.0.1:5001'
options = dict(endpoint_url=endpoint, aws_access_key_id='offline', aws_secret_access_key='offline')
s3 = boto3.client('s3', region_name='us-east-1', **options)
bucket = 'knowledgepilot-local-docs'
s3.create_bucket(Bucket=bucket)
sqs = boto3.client('sqs', region_name='us-west-1', **options)
dlq = sqs.create_queue(QueueName='knowledgepilot-local-dlq')['QueueUrl']
arn = sqs.get_queue_attributes(QueueUrl=dlq, AttributeNames=['QueueArn'])['Attributes']['QueueArn']
queue = sqs.create_queue(QueueName='knowledgepilot-local-ingestion', Attributes={
    'VisibilityTimeout': '300',
    'RedrivePolicy': json.dumps({'deadLetterTargetArn': arn, 'maxReceiveCount': '5'}),
})['QueueUrl']
env = Path(__file__).resolve().parents[1] / '.env'
for key, value in {
    'AWS_ENDPOINT_URL_S3': endpoint, 'AWS_ENDPOINT_URL_SQS': endpoint,
    'S3_BUCKET': bucket, 'S3_REGION': 'us-east-1', 'SQS_REGION': 'us-west-1',
    'SQS_QUEUE_URL': queue, 'SQS_DLQ_URL': dlq,
    'AWS_ACCESS_KEY_ID': 'offline', 'AWS_SECRET_ACCESS_KEY': 'offline',
    'AWS_EC2_METADATA_DISABLED': 'true',
}.items():
    set_key(env, key, value)
env.chmod(0o600)
print('Local Moto bucket and queue/DLQ ready; ignored .env updated.')
