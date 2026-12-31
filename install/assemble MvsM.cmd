rem table_manager_client / TMCGUI are already built into dist\ by assemble.cmd
rem (which BuildAll.cmd runs first). Re-running PyInstaller here just rebuilt the
rem same exes - removed so each spec is frozen exactly once per BuildAll. This
rem script only robocopies the existing dist\ output into the MvsM\ layout.

if not exist "MvsM\config" mkdir "MvsM\config"
robocopy ..\src\config "MvsM\config" BEN*
robocopy ..\src\config "MvsM\config" BBA*
robocopy ..\src\config "MvsM\config" GIB-BBO.conf*
robocopy ..\src\config "MvsM\config" Muppet.conf
if not exist "MvsM\config\opponent" mkdir "MvsM\config\opponent"
robocopy ..\src\config\opponent "MvsM\config\opponent" /E
robocopy ..\BBA\CC "MvsM\BBA\CC" /E
robocopy ..\models\TF2Models "MvsM\models\TF2Models" BEN-*8730*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" BEN-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" BlueChip-*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Brill-21GF-*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" binfo-WJ_* binfo-meckwell_* *-brl_*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" *-acol_*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" *-pidgin_*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" GIB-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Lia-*8730*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Lia-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" MicroBridge-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" QPlus-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Shark-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Robo-*8730*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Robo-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" WBridge5-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" BRL-Sayc-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Meadowlark-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Natural-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" WJ-*8744* Meckwell-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Acol-*8744*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Rays-Sayc-*8744* Rusty-*8744* Jethro-*8744* Tenace-*8744* BridgeBaron-*8744* Pidgin-*8744* CardBot-RL-*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" righty*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" lefty*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Lead*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" dummy_*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" decl_*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Contract*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" Trick*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" SD_*
robocopy ..\models\TF2Models "MvsM\models\TF2Models" RPDD_*
rem cardbot: v3.0 ONNX models and v4.0 native C++ models (config\BENCB.conf)
robocopy ..\models\onnx "MvsM\models\onnx" cardbot_v3_*
robocopy ..\models\cardbot "MvsM\models\cardbot" cardbot_v4_*
robocopy dist\TMCGUI "MvsM" /E
robocopy dist\table_manager_client "MvsM" /E
robocopy dist\table_manager_client\_internal\bin "MvsM\bin" /E
robocopy ..\src\nn "MvsM\nn" *tf2.py* keras_compat.py
robocopy ..\bin "MvsM\bin" /E
copy ..\src\ben.ico "MvsM"
copy ..\src\logo.png "MvsM"