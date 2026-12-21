# Understanding the Risk Predictions (about this tool)

## What does High Risk mean?
In this project, High Risk means the model estimates that an enrolment looks similar to past
enrolments that ended in Fail or Withdrawn. Low Risk means it looks similar to enrolments that ended
in Pass or Distinction.

## Is the prediction certain?
No. It is a probability estimate from a statistical model trained on historical data. A student
predicted as High Risk can still succeed, and support actions can change outcomes.

## Is this an early warning?
Not yet. The current features summarise the whole course, so the tool classifies risk using
full-course activity rather than warning early in the course.

## What is weighted score?
The weighted score is the sum of each submitted assessment score multiplied by its weight divided by
100. It is a partial weighted score, not the final course grade.

## What do the SHAP charts show?
They show which factors pushed the predicted risk up or down for a student. Red bars increase the
predicted risk and green bars decrease it. They describe the model's behaviour, not proven causes.

## What are the recommendations?
They are study-support suggestions based on the student's measured activity, such as submission
timing, platform engagement and consistency of study. They are not medical or psychological advice.
