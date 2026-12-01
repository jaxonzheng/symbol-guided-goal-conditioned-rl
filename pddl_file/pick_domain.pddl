(define (domain stretch_pick)
  (:requirements :strips :typing)

  (:types
    object
  )

  (:predicates
    (on-table ?o - object)
    (aligned ?o - object)
    (holding ?o - object)
    (handempty)
  )

  (:action align
    :parameters (?o - object)
    :precondition (and
      (on-table ?o)
      (handempty)
      )
    :effect (and
      (aligned ?o)
      (on-table ?o)
      (handempty)
      )
  )

  (:action pick
    :parameters (?o - object)
    :precondition (and
      (on-table ?o)
      (aligned ?o)
      (handempty)
    )
    :effect (and
      (holding ?o)
      (not (handempty))
      (not (on-table ?o))
      (not (aligned ?o))
    )
  )

  (:action cluttered_pick
    :parameters (?o - object)
    :precondition (and
      (on-table ?o)
      (handempty)
    )
    :effect (and
      (holding ?o)
       
      (not (handempty))
      (not (on-table ?o))
      (not (aligned ?o))
    )
  )
)
