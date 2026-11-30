#!/usr/bin/env bash
set -euo pipefail

PROFILE="${AWS_PROFILE:-studia}"
REGION="eu-central-1"
FUNCTION="piotr-10117-hello-lambda"
ROLE="${FUNCTION}-role"
aws() { command aws --profile "$PROFILE" --region "$REGION" "$@"; }

cd "$(dirname "$0")"
mkdir -p out

if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
fi
ROLE_ARN=$(aws iam get-role --role-name "$ROLE" --query Role.Arn --output text)

rm -f function.zip && zip -q function.zip lambda_function.py

if aws lambda get-function --function-name "$FUNCTION" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$FUNCTION" --zip-file fileb://function.zip >/dev/null
else
  # A freshly created IAM role is not assumable by Lambda for a few seconds.
  for attempt in 1 2 3 4 5 6; do
    aws lambda create-function --function-name "$FUNCTION" \
      --runtime python3.13 --handler lambda_function.lambda_handler \
      --role "$ROLE_ARN" --zip-file fileb://function.zip \
      --output json > out/create-function.json && break
    sleep 10
  done
fi
aws lambda wait function-updated-v2 --function-name "$FUNCTION"

aws lambda invoke --function-name "$FUNCTION" --log-type Tail \
  --query LogResult --output text out/response.json \
  | base64 --decode > out/invoke-log-tail.txt

echo "--- response ---"; cat out/response.json; echo
echo "--- log tail ---"; cat out/invoke-log-tail.txt
