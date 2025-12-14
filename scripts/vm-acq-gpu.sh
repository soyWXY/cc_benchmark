#!/bin/bash

all_dev=("pci_0000_0a_00_0" "pci_0000_0a_00_1" "pci_0000_0a_00_2" "pci_0000_0a_00_3")
vm_name="enclave"

set -x

vm_state=$(virsh domstate "$vm_name")
if [ "$vm_state" != "shut off" ]; then
  echo "Error: VM '$vm_name' is not powered off. Current state: $vm_state"
  exit 1
fi

# stop display service that uses NV kernel module
sudo systemctl stop gdm3

# disable udev rules to prevent they to auto-reload NV modules
sudo mv /lib/udev/rules.d/71-nvidia.rules /lib/udev/rules.d/71-nvidia.rules.bak
sudo udevadm control --reload-rules

# unload NV kernel modules, to allow virsh nodedev-detach to acquire GPU
sudo modprobe -r nvidia_uvm
sudo modprobe -r nvidia_drm
sudo modprobe -r nvidia_modeset
sudo modprobe -r nvidia
# sudo modprobe -r i2c_nvidia_gpu

for dev in "${all_dev[@]}"; do
  sudo virsh nodedev-detach "$dev"
done

# gdm3 can run with GPU in CPU chip
sudo systemctl start gdm3
