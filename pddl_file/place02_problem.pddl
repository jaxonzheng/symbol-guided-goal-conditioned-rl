(define (problem place-task-stage-2)
  (:domain stretch_place)
  (:objects
    object0 - object
    container0 - container
  )
  (:init
    (holding object0)
    (aligned object0 container0)
  )
  (:goal
    (and
      (in object0 container0)
      (handempty)
    )
  )
)
