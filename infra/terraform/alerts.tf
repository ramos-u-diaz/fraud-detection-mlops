# Fraud alerts go to this topic, and SNS emails whoever is subscribed.
# The email subscription itself is left out of the code on purpose: this repo is
# public, and the address would be published. It stays as you set it up by hand.

resource "aws_sns_topic" "alerts" {
  name = "${var.project}-alerts"
}
