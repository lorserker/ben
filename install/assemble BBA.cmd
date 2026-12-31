rem table_manager_client / TMCGUI are already built into dist\ by assemble.cmd
rem (which BuildAll.cmd runs first). Re-running PyInstaller here just rebuilt the
rem same exes - removed so each spec is frozen exactly once per BuildAll. This
rem script only robocopies the existing dist\ output into the BBA\ layout.

robocopy ..\BBA\CC "BBA\BBA\CC" Acol.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BBA-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BBA-SAYC.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BEN-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BEN-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BlueChip-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Brill-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" GIB-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" GIB-BBO.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Lia-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" MicroBridge.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" QPlus-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" QPlus-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Robo-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Shark-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" WBridge5-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" WBridge5-21GF.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" WJ.bbsa
rem the cards config\opponent refers to
robocopy ..\BBA\CC "BBA\BBA\CC" BBA-ZBridge.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BRL-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Jethro.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Meadowlark.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Meckwell.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" MortyAI.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Natural.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Tenace.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" BridgeBaron.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Pidgin.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Creole.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Rays-Sayc.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" Rusty.bbsa
robocopy ..\BBA\CC "BBA\BBA\CC" CardBot-RL.bbsa

robocopy ..\src\config\opponent "BBA\config\opponent" /E

robocopy ..\src\config "BBA\config" BBA-21GF.conf
robocopy ..\src\config "BBA\config" BBA-SAYC.conf
robocopy ..\src\config "BBA\config" BEN-21GF.conf
robocopy ..\src\config "BBA\config" BEN-Acol.conf
robocopy ..\src\config "BBA\config" BENCB.conf
robocopy ..\src\config "BBA\config" BEN-Sayc.conf
robocopy ..\src\config "BBA\config" GIB-BBO.conf
robocopy ..\src\config "BBA\config" Muppet.conf

robocopy ..\src\config\Robots "BBA\config" BlueChip-Sayc.conf
robocopy ..\src\config\Robots "BBA\config" Brill-21GF.conf
robocopy ..\src\config\Robots "BBA\config" GIB-21GF.conf
robocopy ..\src\config\Robots "BBA\config" Lia-21GF.conf
robocopy ..\src\config\Robots "BBA\config" Q-Plus-21GF.conf
robocopy ..\src\config\Robots "BBA\config" Robo-Sayc.conf
robocopy ..\src\config\Robots "BBA\config" Shark-Sayc.conf
robocopy ..\src\config\Robots "BBA\config" WBridge5-Sayc.conf

robocopy ..\models\TF2Models "BBA\models\TF2Models" /E righty*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E lefty*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Lead*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E dummy_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E decl_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E BEN-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Blue*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Brill-21GF-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E binfo-WJ_* binfo-meckwell_* *-brl_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E *-acol_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E *-pidgin_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E GIB-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Lia-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E MicroBridge-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E QPlus*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Shark-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Robo-Sayc-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E WBridge5-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E BRL-Sayc-* Meadowlark-* Natural-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E WJ-* Meckwell-* Acol-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Rays-Sayc-* Rusty-* Jethro-* Tenace-* BridgeBaron-* Pidgin-* CardBot-RL-*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E SD_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E RPDD_*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Contract*
robocopy ..\models\TF2Models "BBA\models\TF2Models" /E Trick*
rem cardbot: v3.0 ONNX models and v4.0 native C++ models (config\BENCB.conf)
robocopy ..\models\onnx "BBA\models\onnx" cardbot_v3_*
robocopy ..\models\cardbot "BBA\models\cardbot" cardbot_v4_*
robocopy dist\TMCGUI "BBA" /E
robocopy dist\table_manager_client "BBA" /E
robocopy dist\table_manager_client\_internal\bin "BBA\bin" /E
robocopy ..\src\nn "BBA\nn" *tf2.py* keras_compat.py
robocopy ..\bin "BBA\bin" /E
copy ..\src\ben.ico "BBA"
copy ..\src\logo.png "BBA"