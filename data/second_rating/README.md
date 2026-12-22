# Independent second rating of the construct criterion (R1)

The validation-capacity rubric rates, for each of 17 imaging endpoints, the best open reference on four criteria. The first
criterion (R1, construct) asks whether the documented annotation of a resource can measure the endpoint. These ratings were made
by the authors. During peer review they were repeated by an independent radiologist, who rated all 187 endpoint–resource pairs
(17 endpoints by 11 open resources) with the form in this folder. On the form, the rater stated that they had taken no part in
designing or carrying out the study, had not seen the authors' ratings or the results of the manuscript before completing it and had
not consulted the authors about individual ratings. Disagreements were not discussed or resolved, and the authors' ratings were not
changed.

- `Second_rater_form.xlsx`: the blank rating form: instructions and rating scale (sheet 1), the 17 endpoints and what each
  requires (sheet 2), the 11 open resources with their documented reference standards and source documentation (sheet 3), the
  empty rating table (sheet 4) and the questions about the rater (sheet 5). The returned copy carried other titles on sheets 1 and 5
  and, on sheet 4, a title in place of the rating question and a reworded line on filling the cells. The task (which asks the same
  question), the scale and the notes on sheet 1, the endpoints, the descriptions of the resources and the questions on sheet 5 are
  identical to those of this form.
- `independent_ratings.csv`: the returned ratings (Y, yes; P, partial; N, no), one row per endpoint and one column per resource
  (A to K, as in sheet 3 of the form), with the rater's comments.
- `rater_statements.json`: the rater's years of experience in reading head CT, the rater's statements on independence and the
  date of completion. The name, position and institution of the rater are not part of this repository.

The authors' ratings are in `out_delivered/tables/rev_rubric_r1_calls_authors.csv` (written by
`analysis/rev_rubric_robustness.py`). `analysis/rev_second_rater.py` compares the two sets of ratings and writes
`out/rev_second_rater.json` (delivered copy: `out_delivered/rev_second_rater.json`):

- agreement: pairs with identical ratings, and unweighted and linearly weighted Cohen's kappa with bootstrap confidence intervals
  over the 17 endpoints;
- the capacity ratings that follow when the unchanged rubric is applied to the independent ratings in place of the authors'. A pair
  rated partial can support a limited rating at most. For the pairs that the rater rated yes and the authors had not listed as
  candidate references, criteria R2 to R4 are rated by the same rubric code from the documented readers and case counts of the
  resource (`DOCUMENTED` in the script; written after the ratings had been returned);
- robustness: the capacity ratings with the lower and with the higher of the two ratings of every pair, and with the independent
  ratings under the 162 joint threshold combinations of `rev_rubric_robustness.py`.

`bash run_all.sh analysis` in the top folder runs both scripts. To run them alone, first copy the delivered outputs, which they read,
to `out/`:

```
mkdir -p out && cp -R out_delivered/. out/
cd analysis
python rev_rubric_robustness.py
python rev_second_rater.py --ratings ../data/second_rating/independent_ratings.csv
```
