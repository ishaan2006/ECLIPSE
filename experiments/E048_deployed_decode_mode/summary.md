# E048 summary

Selection split, 133 rows. `[host-int]` for int8 and packed32, `[host]` for qat.

| Backend | Constraint | Prompt | Injection | Correct | Valid syntax | Repeated `</calc>` | Ended | Dead ends |
|---|---|---|---|---:|---:|---:|---:|---:|
| int8 | grammar_once | segments | strip929 | 113 | 132 | 7 | 133 | 0 |
| int8 | grammar_once | whole | strip929 | 110 | 131 | 9 | 133 | 0 |
| int8 | grammar | segments | keep929 | 111 | 132 | 0 | 133 | 0 |
| int8 | grammar | segments | strip929 | 111 | 132 | 7 | 133 | 0 |
| int8 | grammar | whole | keep929 | 108 | 131 | 0 | 133 | 0 |
| int8 | grammar | whole | strip929 | 108 | 131 | 9 | 133 | 0 |
| int8 | none | segments | keep929 | 78 | 132 | 0 | 133 | 0 |
| int8 | none | segments | strip929 | 78 | 132 | 8 | 133 | 0 |
| int8 | none | whole | keep929 | 77 | 130 | 0 | 133 | 0 |
| int8 | none | whole | strip929 | 77 | 130 | 9 | 133 | 0 |
| int8 | numbers | segments | strip929 | 110 | 131 | 7 | 133 | 0 |
| int8 | numbers | whole | keep929 | 107 | 130 | 0 | 133 | 0 |
| int8 | numbers | whole | strip929 | 107 | 130 | 9 | 133 | 0 |
| packed32 | numbers | whole | keep929 | 108 | 131 | 0 | 133 | 0 |
| qat | grammar_once | segments | keep929 | 113 | 132 | 0 | 133 | 0 |
| qat | grammar_once | segments | strip929 | 113 | 132 | 6 | 133 | 0 |
| qat | grammar_once | whole | keep929 | 113 | 131 | 0 | 133 | 0 |
| qat | grammar_once | whole | strip929 | 113 | 131 | 7 | 133 | 0 |
| qat | grammar | segments | keep929 | 110 | 132 | 0 | 133 | 0 |
| qat | grammar | segments | strip929 | 110 | 132 | 6 | 133 | 0 |
| qat | grammar | whole | keep929 | 111 | 131 | 0 | 133 | 0 |
| qat | grammar | whole | strip929 | 111 | 131 | 7 | 133 | 0 |
| qat | none | segments | keep929 | 75 | 131 | 0 | 133 | 0 |
| qat | none | segments | strip929 | 75 | 131 | 8 | 133 | 0 |
| qat | none | whole | keep929 | 76 | 129 | 0 | 133 | 0 |
| qat | none | whole | strip929 | 76 | 129 | 7 | 133 | 0 |
| qat | numbers | segments | keep929 | 110 | 131 | 0 | 133 | 0 |
| qat | numbers | segments | strip929 | 110 | 131 | 6 | 133 | 0 |
| qat | numbers | whole | keep929 | 110 | 130 | 0 | 133 | 0 |
| qat | numbers | whole | strip929 | 110 | 130 | 7 | 133 | 0 |

## Paired comparisons (b = wrong to right, c = right to wrong; keep needs b - c >= 5 and p < 0.1)

| Candidate | Incumbent | b | c | b - c | one-sided p | Passes |
|---|---|---:|---:|---:|---:|---|
| int8_numbers_whole_strip929 | int8_none_whole_strip929 | 30 | 0 | 30 | 9.313e-10 | yes |
| int8_grammar_whole_strip929 | int8_none_whole_strip929 | 31 | 0 | 31 | 4.657e-10 | yes |
| int8_grammar_once_whole_strip929 | int8_none_whole_strip929 | 33 | 0 | 33 | 1.164e-10 | yes |
| int8_grammar_whole_strip929 | int8_numbers_whole_strip929 | 1 | 0 | 1 | 0.5 | no |
| int8_grammar_once_whole_strip929 | int8_grammar_whole_strip929 | 2 | 0 | 2 | 0.25 | no |
| int8_none_segments_strip929 | int8_none_whole_strip929 | 10 | 9 | 1 | 0.5 | no |
| int8_grammar_segments_strip929 | int8_grammar_whole_strip929 | 6 | 3 | 3 | 0.2539 | no |
| int8_grammar_whole_keep929 | int8_grammar_whole_strip929 | 0 | 0 | 0 | 1 | no |
| qat_numbers_whole_strip929 | qat_none_whole_strip929 | 34 | 0 | 34 | 5.821e-11 | yes |
| qat_grammar_whole_strip929 | qat_none_whole_strip929 | 35 | 0 | 35 | 2.91e-11 | yes |
| qat_grammar_once_whole_strip929 | qat_none_whole_strip929 | 37 | 0 | 37 | 7.276e-12 | yes |
| qat_grammar_whole_strip929 | qat_numbers_whole_strip929 | 1 | 0 | 1 | 0.5 | no |
| qat_grammar_once_whole_strip929 | qat_grammar_whole_strip929 | 2 | 0 | 2 | 0.25 | no |
| qat_none_segments_strip929 | qat_none_whole_strip929 | 8 | 9 | -1 | 0.6855 | no |
| qat_grammar_segments_strip929 | qat_grammar_whole_strip929 | 4 | 5 | -1 | 0.7461 | no |
| qat_grammar_whole_keep929 | qat_grammar_whole_strip929 | 0 | 0 | 0 | 1 | no |
| int8_numbers_whole_keep929 | int8_none_whole_strip929 | 30 | 0 | 30 | 9.313e-10 | yes |
| packed32_numbers_whole_keep929 | int8_numbers_whole_keep929 | 11 | 10 | 1 | 0.5 | no |

## Constraint coverage of gold training expressions `[host-int]`

2556 gold `<calc>` spans in 2524 training rows (133 selection rows excluded).

| Mode | Accepted | Share | First rejected examples |
|---|---:|---:|---|
| numbers | 2550 | 0.9977 | (2+3)*4, 25*100, 6*5*4*3*2*1, 3-1, 365+1 |
| grammar | 2550 | 0.9977 | (2+3)*4, 25*100, 6*5*4*3*2*1, 3-1, 365+1 |
| grammar_once | 2546 | 0.9961 | (2+3)*4, 25*100, 3*60*60, 6*5*4*3*2*1, 60*60 |
