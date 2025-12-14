#!/bin/bash

all_dev=("pci_0000_0a_00_0" "pci_0000_0a_00_1" "pci_0000_0a_00_2" "pci_0000_0a_00_3")
vm_name="enclave"

set -x

vm_state=$(virsh domstate "$vm_name")
if [ "$vm_state" != "shut off" ]; then
  echo "Error: VM '$vm_name' is not powered off. Current state: $vm_state"
  exit 1
fi

sudo modprobe -r vfio-pci

# recover udev rules
sudo cp /lib/udev/rules.d/71-nvidia.rules.bak /lib/udev/rules.d/71-nvidia.rules
sudo udevadm control --reload-rules

for dev in "${all_dev[@]}"; do
  sudo virsh nodedev-reattach "$dev"
done

# in case of virsh nodedev-reattach not loading NV modules
sudo modprobe nvidia
sudo modprobe nvidia_modeset
sudo modprobe nvidia_drm
sudo modprobe nvidia_uvm
# sudo modprobe i2c_nvidia_gpu
