(define (problem sequence-pick-place-2objects)
  (:domain sequence_pick_place)

  (:objects
    object0 object1 - object
    container0 - container
  )

  (:init
    (on-table object0)
    (on-table object1)
    (handempty)
  )

  (:goal
    (and
      (holding object0)
      (on-table object1)
    )
  )
)
