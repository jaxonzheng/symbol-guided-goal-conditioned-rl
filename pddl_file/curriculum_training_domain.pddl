(define (domain sequence_pick_place)
  (:requirements :strips :typing :negative-preconditions :adl)

  (:types
    object container
  )

  (:predicates
    (on-table ?o - object)
    (holding ?o - object)
    (gripper-aligned ?o - object)
    (handempty)
    (in ?o - object ?c - container)
    (aligned ?o - object ?c - container)
  )

  (:action align
    :parameters (?o - object)
    :precondition (and
      (on-table ?o)
      (handempty)
      (not (gripper-aligned ?o))
      )
    :effect (and
      (forall (?other - object)
        (not (gripper-aligned ?other)))
      (gripper-aligned ?o)
      )
  )

  (:action pick
    :parameters (?o - object)
    :precondition (and
      (on-table ?o)
      (gripper-aligned ?o)
      (handempty)
    )
    :effect (and
      (forall (?other - object)
        (not (gripper-aligned ?other)))
      (holding ?o)
      (not (handempty))
      (not (on-table ?o))
      (not (gripper-aligned ?o))
    )
  )
  
  (:action cluttered_pick
    :parameters (?o - object)
    :precondition (and
      (on-table ?o)
      (handempty)
    )
    :effect (and
      (forall (?other - object)
        (not (gripper-aligned ?other)))
      (holding ?o)
      (not (handempty))
      (not (on-table ?o))
    )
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
      (forall (?other-container - container)
        (not (aligned ?o ?other-container)))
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
      (forall (?other-container - container)
        (not (in ?o ?other-container)))
      (forall (?other-container - container)
        (not (aligned ?o ?other-container)))
      (in ?o ?c)
      (handempty)
      (not (holding ?o))
      (not (aligned ?o ?c))
    )
  )

  (:action place_sequence
    :parameters (?o - object ?c - container)
    :precondition (and
      (holding ?o)
      (not (handempty))
      (not (on-table ?o))
    )
    :effect (and
      (forall (?other-container - container)
        (not (in ?o ?other-container)))
      (forall (?other-container - container)
        (not (aligned ?o ?other-container)))
      (in ?o ?c)
      (handempty)
      (not (holding ?o))
      (not (aligned ?o ?c))
    )
  )
)
