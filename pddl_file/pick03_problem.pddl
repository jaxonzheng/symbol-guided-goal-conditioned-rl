(define (problem pick-task-stage-3)
  (:domain stretch_pick)
  (:objects
  object0 object1 object2 - object
  )
  (:init
  (on-table object0)
  (on-table object1)
  (on-table object2)
  (handempty)
  )  

  (:goal
    (and
      (on-table object1)
      (on-table object2)
      (holding object0)
    )
  )
)
