# Lambda container image for the second-pass scoring handler (stage 6).
#
# Build from the repo root:
#   docker build -f docker/scoring.Dockerfile -t fraud-scoring-v2 .
#
# Compared with the first-pass Dockerfile:
# - installs the fraud_detection package itself, so the handler runs the same
#   code that trained and evaluated the model
# - no TensorFlow, and the CPU-only XGBoost build: a smaller image loads
#   faster on a Lambda cold start
# - the model is NOT baked into the image; the handler loads the champion from
#   S3, so promoting or rolling back a model needs no new image
FROM public.ecr.aws/lambda/python:3.12

# Dependencies first, in their own layer, so code-only changes rebuild fast.
COPY pyproject.toml README.md constraints.txt ${LAMBDA_TASK_ROOT}/
RUN mkdir -p ${LAMBDA_TASK_ROOT}/src/fraud_detection \
    && touch ${LAMBDA_TASK_ROOT}/src/fraud_detection/__init__.py \
    && pip install --no-cache-dir "${LAMBDA_TASK_ROOT}[serving]" \
       -c ${LAMBDA_TASK_ROOT}/constraints.txt

COPY src/fraud_detection ${LAMBDA_TASK_ROOT}/src/fraud_detection
RUN pip install --no-cache-dir --no-deps --force-reinstall "${LAMBDA_TASK_ROOT}"

CMD ["fraud_detection.serving.lambda_handler"]
