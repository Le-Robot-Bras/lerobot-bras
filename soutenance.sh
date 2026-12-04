#!/usr/bin/env bash
# soutenance.sh - commandes de démonstration pour la soutenance (simulation).
# Ne modifie aucun code : lance uniquement des commandes ros2 en lecture et les
# services déjà exposés par le projet (/brain/start, /sim/reset_object).
#
# Prérequis : la stack tourne déjà  ->  ./docker/pick_place.sh
#
#   ./soutenance.sh              liste des points
#   ./soutenance.sh nodes        Axe 1 : liste des topics, séparation des nodes
#   ./soutenance.sh joints       Axe 1 : /joint_states et /joint_command
#   ./soutenance.sh qos          Axe 2 : fréquence caméra et QoS
#   ./soutenance.sh calib        Axe 2 : calibration caméra (TF + intrinsèques)
#   ./soutenance.sh fk           Axe 3 : cinématique directe
#   ./soutenance.sh brain        Axe 4 : machine à états en direct
#   ./soutenance.sh boucle [s]   Axe 4 : cube déplacé en cours de route (délai en s, défaut 4)
#   ./soutenance.sh robustesse   Axe 5 : taux de succès, HSV contre YOLO en faible lumière
#   ./soutenance.sh main         Axe 7 : topics de la détection de la main
#   ./soutenance.sh danse        Axe 7 : danse en simulation (terminal 1, musique sur "Dance Output")
#   ./soutenance.sh danse-rviz   Axe 7 : la même danse affichée dans RViz (terminal 2)
#   ./soutenance.sh tout         tous les points ROS à la suite (sans robustesse)
#
# Chaque commande est affichée avant d'être lancée : Entrée pour l'exécuter.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export DOCKER_CLI_HINTS=false   # masque le message "What's next / Gordon" de Docker Desktop
COMPOSE=(docker compose -f "$ROOT/docker/docker-compose.yml" -f "$ROOT/docker/docker-compose.vnc.yml")
ROS='source /opt/ros/jazzy/setup.bash && source /ros2_ws/install/setup.bash && export PYTHONUNBUFFERED=1'
# Interpréteur hôte pour tools/eval_pick_place.py (uv télécharge les dépendances au premier lancement).
PY="${PY:-uv run --project sim --with opencv-python-headless --with pin --with coal --with ultralytics python}"

titre() { printf '\n\033[1;36m=== %s ===\033[0m\n' "$*"; }
note()  { printf '\033[0;33m    %s\033[0m\n' "$*"; }

# Affiche une commande, attend Entrée, puis l'exécute dans le conteneur control.
ros() {
  printf '\n\033[1;32m$ %s\033[0m' "$*"
  read -r _
  "${COMPOSE[@]}" exec control bash -lc "$ROS && $*"
}

# Idem sur la machine hôte (outils hors ROS).
hote() {
  printf '\n\033[1;32m$ %s\033[0m' "$*"
  read -r _
  (cd "$ROOT" && eval "$*"; rm -rf sim/so101_sim.egg-info)   # résidu de build créé par uv
}

verifier_stack() {
  "${COMPOSE[@]}" exec -T control true >/dev/null 2>&1 </dev/null \
    || { echo "Le conteneur control ne tourne pas : lance d'abord ./docker/pick_place.sh"; exit 1; }
}

p_nodes() {
  titre "Axe 1 - Liste des topics et séparation des nodes"
  note "Un node par rôle : driver (simu ou matériel), perception, brain, robot_state_publisher."
  ros "ros2 node list"
  ros "ros2 topic list -t"
  ros "ros2 service list | grep -v -E 'parameter|type_description'"
  note "Détail d'un node : ce qu'il publie, ce qu'il écoute, ses services."
  ros 'for n in $(ros2 node list | grep -E "driver|brain|perception"); do ros2 node info $n; done'
}

p_joints() {
  titre "Axe 1 - /joint_states et /joint_command"
  note "/joint_states : publié par le driver à 30 Hz, radians (pince convertie en rad URDF)."
  ros "timeout 6 ros2 topic hz /joint_states"
  ros "ros2 topic echo /joint_states --once"
  note "/joint_command : radians pour les 5 joints, pince en pourcentage d'ouverture."
  ros "ros2 topic info -v /joint_command"
}

p_qos() {
  titre "Axe 2 - Fréquence caméra et QoS"
  note "Attendu : environ 10 Hz (timer CAMERA_HZ du driver)."
  ros "timeout 8 ros2 topic hz /external_cam/image_raw"
  note "Publisher RELIABLE depth 10 ; perception abonnée en BEST_EFFORT (sensor data) : compatible."
  ros "ros2 topic info -v /external_cam/image_raw"
  ros "timeout 6 ros2 topic bw /external_cam/image_raw"
  note "Sortie de la perception : pose du cube dans base_link, ~6-7 Hz mesurés (traitement image)."
  note "Publiée seulement si le cube est vu sur la table : on remet d'abord un cube."
  ros "ros2 service call /brain/stop std_srvs/srv/Trigger >/dev/null; ros2 service call /sim/reset_object std_srvs/srv/Trigger >/dev/null; sleep 2; timeout 6 ros2 topic hz /object_position"
  ros "ros2 topic echo /object_position --once"
}

p_calib() {
  titre "Axe 2 - Calibration caméra"
  note "Extrinsèques : pose de la caméra dans base_link, publiée en TF statique par la perception."
  ros "timeout 5 ros2 run tf2_ros tf2_echo base_link external_cam"
  note "Intrinsèques : matrice K et distorsion D."
  ros "ros2 topic echo /external_cam/camera_info --once"
  note "Simu : valeurs MuJoCo. Réel : damier (K, D) puis marqueur ArUco + solvePnP (pose)."
}

p_fk() {
  titre "Axe 3 - Cinématique directe"
  note "FK du brain : pose du bout de la pince calculée depuis /joint_states (pinocchio + URDF)."
  ros "ros2 topic echo /end_effector_pose --once"
  note "Même chaîne calculée par robot_state_publisher : les deux positions doivent concorder."
  ros "timeout 5 ros2 run tf2_ros tf2_echo base_link gripper_frame_link"
  note "Validation chiffrée hors ROS : erreur IK/FK mesurée dans MuJoCo sur 200 cibles."
  hote "$PY tools/eval_pick_place.py --ik-test 200"
}

p_brain() {
  titre "Axe 4 - Machine à états du brain"
  note "HOME > OBSERVE > APPROACH > DESCEND > GRASP > LIFT > TRANSPORT > RELEASE > RETREAT > DONE (+ RETRY)."
  ros "ros2 service call /sim/reset_object std_srvs/srv/Trigger"
  ros "ros2 service call /brain/start std_srvs/srv/Trigger && timeout 60 ros2 topic echo /brain_state --field data"
}

p_boucle() {
  local delai="${1:-4}"
  titre "Axe 4 - Boucle fermée : cube déplacé pendant l'approche"
  note "Le cube est déplacé ${delai} s après le départ. Attendu : retour en HOME puis nouvelle observation."
  note "Si le déplacement tombe trop tôt ou trop tard, relancer avec un autre délai : ./soutenance.sh boucle 6"
  ros "ros2 service call /brain/start std_srvs/srv/Trigger && (sleep ${delai}; ros2 service call /sim/reset_object std_srvs/srv/Trigger >/dev/null; echo '>>> CUBE DEPLACE <<<') & timeout 75 ros2 topic echo /brain_state --field data"
}

p_robustesse() {
  titre "Axe 5 - Robustesse (hors ROS, même code brain + perception)"
  note "Cube à une position et une orientation aléatoires à chaque épisode."
  hote "$PY tools/eval_pick_place.py --episodes 20"
  note "Faible lumière : le seuillage HSV décroche, YOLO tient. C'est la justification du second détecteur."
  hote "$PY tools/eval_pick_place.py --perception-test 40 --detector hsv --lighting 0.2"
  hote "$PY tools/eval_pick_place.py --perception-test 40 --detector yolo --lighting 0.2"
  note "Éclairage aléatoire sur un pick-and-place complet."
  hote "$PY tools/eval_pick_place.py --episodes 10 --detector yolo --lighting random"
}

p_main() {
  titre "Axe 7 - Détection de la main"
  ros "ros2 topic list -t | grep -E 'hand|mediapipe|yolo|aruco'"
  note "Geste et doigts détectés (JSON), au rythme de la caméra."
  ros "timeout 6 ros2 topic hz /hand/fingers_state"
  ros "ros2 topic echo /hand/fingers_state --once"
  note "Position 3D estimée de la main dans base_link (réutilise le repère de la phase 1)."
  ros "ros2 topic echo /hand/virtual_pose --once"
  note "Réutilisation phase 1 : hand_control commande le bras par le même /joint_command que le brain."
  ros "ros2 topic info -v /joint_command"
}

DANCE='uv run --no-project --python 3.12 --with mediapipe --with demucs --with torchaudio --with sounddevice --with numpy --with mujoco --with opencv-python-headless python tools/dance_live.py'

p_danse() {
  titre "Axe 7 - Danse en simulation"
  note "Sortie son du Mac = 'Dance Output' (casque + BlackHole) : la musique est jouée ET capturée."
  note "Si besoin : swift tools/macos_multi_output.swift \"External Headphones\""
  hote "$DANCE --list-devices"
  note "Vérification hors musique : tous les mouvements respectent limites articulaires et collisions."
  hote "$DANCE --check-moves"
  note "Lancer la musique, puis ouvrir http://localhost:8011 (jumeau MuJoCo, BPM, style, section, mouvement)."
  note "Ctrl-C pour arrêter. --ros-bridge diffuse l'état pour RViz (./soutenance.sh danse-rviz)."
  hote "$DANCE --device 'BlackHole 2ch' --ros-bridge"
}

p_danse_rviz() {
  titre "Axe 7 - La danse dans RViz (réutilisation URDF + TF + RViz de la phase 1)"
  note "Le driver est arrêté : c'est dance_bridge qui publie /joint_states à sa place."
  note "Après la démo, pour retrouver le driver : docker compose restart control (depuis docker/)."
  ros "pkill -f driver_node; ros2 topic info -v /joint_states | grep -E 'Node name|Endpoint type'"
  note "RViz : http://localhost:6080/vnc.html?autoconnect=true&resize=scale  -  Ctrl-C pour arrêter."
  ros "ros2 run so101_driver dance_bridge --ros-args -p host:=host.docker.internal -p port:=5600"
}

case "${1:-}" in
  danse)      p_danse ;;
  danse-rviz) verifier_stack; p_danse_rviz ;;
  nodes)      verifier_stack; p_nodes ;;
  joints)     verifier_stack; p_joints ;;
  qos)        verifier_stack; p_qos ;;
  calib)      verifier_stack; p_calib ;;
  fk)         verifier_stack; p_fk ;;
  brain)      verifier_stack; p_brain ;;
  boucle)     verifier_stack; p_boucle "${2:-4}" ;;
  robustesse) p_robustesse ;;
  main)       verifier_stack; p_main ;;
  tout)       verifier_stack; p_nodes; p_joints; p_qos; p_calib; p_fk; p_brain; p_boucle 4; p_main ;;
  *)          sed -n '2,21p' "$0"; exit 2 ;;
esac
