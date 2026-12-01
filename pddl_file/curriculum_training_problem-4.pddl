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
      (in object0 container0)
      (in object1 container0)
    )
  )
)
