# The live path: transactions arrive in Kinesis, and the event source mapping
# hands them to the Lambda in batches. `count` lets enable_streaming switch both
# on and off together: count = 0 means "this resource should not exist".

resource "aws_kinesis_stream" "transactions" {
  count = var.enable_streaming ? 1 : 0

  name             = "${var.project}-transactions"
  shard_count      = 1
  retention_period = 24

  stream_mode_details {
    stream_mode = "PROVISIONED"
  }
}

resource "aws_lambda_event_source_mapping" "transactions" {
  count = var.enable_streaming ? 1 : 0

  function_name     = aws_lambda_function.scoring.arn
  event_source_arn  = aws_kinesis_stream.transactions[0].arn
  starting_position = "LATEST"
  batch_size        = 100
}
