#!/bin/sh

apt-get update
apt-get install add-apt-repository -y
dpkg -i cuda-repo-debian12-12-6-local_12.6.2-560.35.03-1_amd64.deb
cp /var/cuda-repo-debian12-12-6-local/cuda-*-keyring.gpg /usr/share/keyrings/
add-apt-repository contrib
apt-get update
apt-get -y install cuda-toolkit-12-6