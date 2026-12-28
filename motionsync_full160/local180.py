"""Shared ARP chain and saved-scene properties for the quick edit panel."""
import bpy
from bpy.props import EnumProperty,IntProperty

def chain(arm,part):
 names=('arm','forearm','hand') if part[0]=='H' else ('thigh','leg','foot')
 return [arm.pose.bones['c_'+n+'_fk.'+part[-1]] for n in names]

def props():
 bpy.types.Scene.lock181=bpy.props.BoolProperty(name='保持握柄或脚底朝向',default=True)
 bpy.types.Scene.part180=EnumProperty(name='目标',items=[('Hl','左手',''),('Hr','右手',''),('Fl','左脚',''),('Fr','右脚','')])
 bpy.types.Scene.radius180=IntProperty(name='前后影响帧数',min=0,max=90,default=6)
def cleanup():
 del bpy.types.Scene.lock181
 del bpy.types.Scene.part180,bpy.types.Scene.radius180
