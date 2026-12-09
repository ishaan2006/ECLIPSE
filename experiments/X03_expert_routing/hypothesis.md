# X03 hypothesis: tokens routed per expert per layer [host]

Same run as X01. Share of an expert = its bank_opportunities / sum of bank_opportunities over the 4 experts of that layer.

Prediction: no layer is collapsed: the largest expert share in every layer is below 70%.
Falsifying number: any layer with one expert holding 70% or more of the layer's routed rows.
