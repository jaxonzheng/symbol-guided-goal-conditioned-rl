(define (domain stretch_place)
  (:requirements :strips :typing :negative-preconditions)

  (:types
    object container
  )

  (:predicates
    (on-table ?o - object)
    (holding ?o - object)
    (handempty)
    (in ?o - object ?c - container)
    (aligned ?o - object ?c - container)
  )

  (:action move_align
    :parameters (?o - object ?c - container)
    :precondition (and
      (holding ?o)
      (not (handempty))
      (not (on-table ?o))
      (not (aligned ?o ?c))
    )
    :effect (and
      (aligned ?o ?c)
      (holding ?o)
    )
  )

  (:action place
    :parameters (?o - object ?c - container)
    :precondition (and
      (holding ?o)
      (aligned ?o ?c)
    )
    :effect (and
      (in ?o ?c)
      (handempty)
      (not (holding ?o))
      (not (aligned ?o ?c))
    )
  )
)
