# MongoDB published-chart reference values

MongoDB does not publish the raw result table behind its current vector-search
benchmark charts. This directory records a small set of chart-digitized values
so the Astra pilot can be plotted beside the official MongoDB reference without
presenting visual estimates as raw measurements.

## Extraction contract

- Source: MongoDB's official 15.3M-vector, 2048-dimensional benchmark images.
- Operating points: `k=10, numCandidates=50` and
  `k=100, numCandidates=200`, matching the points used in MongoDB's
  concurrency chart for its stated 90-95% recall target.
- Method: read marker positions against the published chart axes. For the bar
  chart, calibrate the pixel baseline and horizontal grid lines, then convert
  each bar top linearly to QPS.
- Precision: values are deliberately rounded and carry an explicit absolute
  uncertainty. They should not be treated as exact MongoDB observations.
- Latency: the official chart labels the metric as latency but does not name
  the aggregation statistic. The report therefore compares MongoDB
  "chart-reported latency" with Astra client p50, and does not call them the
  same statistic.

The source URLs and uncertainty for every extracted value are stored directly
in `mongodb_published_estimates.csv`.

## Important comparability limits

The Astra rows are measured on 50K 1536-dimensional public OpenAI-generated
vectors from a California client to AWS us-east-2 using the Data API. The
MongoDB chart estimates represent a 15.3M 2048-dimensional Voyage corpus,
same-region EC2 clients in us-east-1, and dedicated Search Nodes. The combined
charts are reference comparisons, not a controlled product ranking.
