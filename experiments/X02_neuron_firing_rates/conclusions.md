# X02 conclusions [host]

Hypothesis supported. Of 6,144 neurons: 4 dead (limit 614), 167 rare (rate <= 1% of eligible rows), 0 always-on (limit 62).
All 4 dead neurons have pre-mask activity (64 to 360 rows) but are never in the top 32; none is dead because ReLU is
always zero. Dead: layer 0 one, layer 3 one, layer 5 two. No bank was unvisited. Caveat: 133 rows, 5,601 positions;
the rare and dead sets depend on this sample. Rate is over the rows routed to the neuron's expert.
