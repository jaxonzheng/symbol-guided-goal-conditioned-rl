(define (problem place-task-stage-1)
  (:domain stretch_place)
  (:objects
    object0 - object
    container0 - container
  )
  (:init
    (holding object0)
  )
  (:goal
    (and
      (aligned object0 container0)
    )
  )
)
