"""Phase script. The temporal driver supplies the mesh, time step and checkpoint hooks."""
# Resolve the shared implementation independently of the working directory.
from pathlib import Path
import sys
from affine_basis import Basisfunc_value
from spherical_overlay import SphereOverlay
from spherical_interface_assembly import assemble_spherical_interface
from performance import LinearSolverContext, combine_interface_and_bulk, configured_threads, append_rigid_body_block
from volume_blocks import VolumeForms

from ngsolve import *

import ngsolve
import numpy as np
from itertools import chain
from netgen.meshing import *
from netgen.occ import *
from netgen.csg import *
from typing import Dict
import multiprocessing
from scipy.spatial import Delaunay
import math
import copy
import time
from netgen.read_gmsh import ReadGmsh
from mesh_functions import Rotato, MeshCouple, SphereInCube, RotatoInSphere, Search_BND, Dof_loca, Pos_Transformer

h = phase_h
mesh_out = __outer()
mesh_ro = __solid_surface()
mesh_RO = __solid_volume()


SetNumThreads(configured_threads())
with TaskManager():
    mesh_In,sphere_pnum = __inner()

    mesh_Out = __outer()

    mesh_ALL, Int_ind = __combined()

'''
mesh_ALL有七个边界信息，一个AI信息：rotator，xmin, xmax, ymin, ymax, zmin, zmax;   sphere
'''

datadir = powered_dir
solu_np = np.load(os.path.join(datadir,'solu.npy'))
Coord_old = np.load(os.path.join(datadir,'Coord_old.npy'))
Ori_CoordsInt = np.load(os.path.join(datadir,'Ori_CoordsInt.npy'))
I_r = np.load(os.path.join(datadir,'I_r.npy'))
# Keep the same inertia at release.
soldata = np.load(os.path.join(datadir,'soldata.npy'),allow_pickle=True).item()

start_time = soldata['t'][-1]
omega_x = soldata['omega_x'][-1]
omega_y = soldata['omega_y'][-1]
omega_z = soldata['omega_z'][-1]

tau = Parameter(0) # 时间步长
mu = 0.01 # 方程参数mu
T = phase_time
f1,f2,f3 = 0,0,0
RhsFunc1 = CF((f1,f2,f3))  # 方程右端源项
RhsFunc2 = CF(0)  # 方程右端源项
RhsFunc3 = CF(0)  # 方程右端源项



# 分别定义内部区域的有限元空间以及外部区域的速度有限元空间, 并使用Compress改善内存使用
Vfes_int = Compress(VectorH1(mesh_ALL, definedon="mat_int", order=2, dirichlet="rotator"))
Vfes_ext = Compress(VectorH1(mesh_ALL, definedon="mat_ext", order=2, dirichlet="xmin|xmax|ymin|ymax|zmin|zmax"))

# 内外区域有限元空间合并
Vfes_all = Vfes_int * Vfes_ext

#向量空集的总自由度，先排U再排p，所以要记录
num_Vdof = Vfes_all.ndof

# 速度函数
U_n = GridFunction(Vfes_all)
Vx_n = GridFunction(Vfes_all)
Vy_n = GridFunction(Vfes_all)
Vz_n = GridFunction(Vfes_all)
# 有限元空间类型，用来表示标量有限元空间，后面用来表示lambda和mu
Cspace = NumberSpace(mesh_ALL)

# 应该为网格形变函数空间，只需要在单元顶点处进行变化，所以此处order=1
V_Deform = Compress(VectorH1(mesh_ALL, definedon="mat_int", order=1))

# 新旧网格的形变函数
deform_old = GridFunction(V_Deform)
deform_new = GridFunction(V_Deform)

# 此处利用函数生成内部区域节点信息
Int_P = GridFunction(V_Deform)
Int_P.Set(CF((x,y,z)),definedon="mat_int")

#最终得到的为所有内部区域计算节点的坐标值，因为其函数为CF(x,y,z)
Int_Coords = Pos_Transformer(Int_P)

#记录网格节点信息
Coords = np.array([v.point for v in mesh_ALL.vertices])
CoordsInt = copy.deepcopy(Coords)
CoordsExt = copy.deepcopy(Coords)

#利用内部节点编号获得内部节点坐标
# Ori_CoordsInt = copy.deepcopy(CoordsInt[Int_ind,:])

# 网格变换函数
w = GridFunction(V_Deform)

# 新项
xGamma =  GridFunction(Vfes_all)
yGamma =  GridFunction(Vfes_all)
zGamma =  GridFunction(Vfes_all)

# 分别定义内部区域的有限元空间以及外部区域的压力有限元空间
pfes_int = Compress(H1(mesh_ALL, definedon="mat_int", order=1))
pfes_ext = Compress(H1(mesh_ALL, definedon="mat_ext", order=1))
# 全局压力空间
pfes_all = pfes_int * pfes_ext

# 全计算空间
fes = Vfes_all*pfes_all*Cspace

# 速度，压力的检验函数空间和试探函数空间
all_dof = fes.ndof
u_I,u_O,p_I,p_O,C_trial = fes.TrialFunction()
v_I,v_O,q_I,q_O,C_test = fes.TestFunction()

# 压力空间在全计算区域积分为0所对应的双线性形式
volume = VolumeForms(fes, Vfes_all, pfes_all, Cspace, U_n, w, tau, mu,
                     RhsFunc1, RhsFunc2, RhsFunc3, bonus_order=0)
B_uv, B_uv_2 = volume.mass, volume.momentum
B_vp, B_uq = volume.gradient, volume.divergence
B_Ctrial_q, B_Ctest_p = volume.mean_column, volume.mean_row
Rhs_u_old, Rhs_F = volume.old_rhs, volume.source_rhs

Ntset = phase_steps
t_old = 0 # 前时间层时刻
dt = T/Ntset # 时间步长
tau.Set(dt) # 将步长设置给tau

mesh_ALL.UnsetDeformation() #初始化网格，消除形变
# Reuse invariant mass and pressure-mean matrices on the reference mesh.
B_uv.Assemble()
Matuv_old = B_uv.mat.CreateMatrix()
B_Ctrial_q.Assemble()
B_Ctest_p.Assemble()
linear_solver = LinearSolverContext(mesh_ALL, [Vfes_int, Vfes_ext],
                                    [pfes_int, pfes_ext], dt, mu, preferred_inverse="pardiso")

# 速度U的初值
U_n.vec.data = BaseVector(solu_np)
# 后面用来定义速度u以及p的Dirichlet边界条件
gfu = GridFunction(fes)

# 速度u以及压力p的可视化
Visual_V_Deform = Compress(VectorH1(mesh_In, order=1))
Deform_Visual = GridFunction(Visual_V_Deform)

Visual_Int = Compress(H1(mesh_In, order=2))
Visual_Out = Compress(H1(mesh_Out, order=2))
Vector_Visual_Int = Compress(VectorH1(mesh_In, order=2))
Vector_Visual_Out = Compress(VectorH1(mesh_Out, order=2))


u_in = GridFunction(Vector_Visual_Int)
u_out = GridFunction(Vector_Visual_Out)

num_in_ux = GridFunction(Visual_Int)
num_in_uy = GridFunction(Visual_Int)
num_in_uz = GridFunction(Visual_Int)
num_out_ux = GridFunction(Visual_Out)
num_out_uy = GridFunction(Visual_Out)
num_out_uz = GridFunction(Visual_Out)

exact_in_ux = GridFunction(Visual_Int)
exact_in_uy = GridFunction(Visual_Int)
exact_in_uz = GridFunction(Visual_Int)
exact_out_ux = GridFunction(Visual_Out)
exact_out_uy = GridFunction(Visual_Out)
exact_out_uz = GridFunction(Visual_Out)

Visual_Int_1 = Compress(H1(mesh_In, order=1))
Visual_Out_1 = Compress(H1(mesh_Out, order=1))

num_in_p = GridFunction(Visual_Int_1)
num_out_p = GridFunction(Visual_Out_1)

exact_in_p = GridFunction(Visual_Int_1)
exact_out_p = GridFunction(Visual_Out_1)

N1_in = len(num_in_ux.vec.data)
N1_out = len(num_out_ux.vec.data)
N2_in = len(num_in_p.vec.data)
N2_out = len(num_out_p.vec.data)

'''
区域及网格剖分信息！！！！，先编写程序主体部分，此处最后处理
'''
####################################################################################
#人工界面处的界面二维单元节点Coord1，Coord2，Coord3
# Keep each side's face order aligned with Dof_loca and its bulk polynomials.
inner_face_vertices = np.array([[v.nr for v in face.vertices]
                                for face in Vfes_int.Elements(BND) if face.mat == 'sphere'])
outer_face_vertices = np.array([[v.nr for v in face.vertices]
                                for face in Vfes_ext.Elements(BND) if face.mat == 'sphere'])
r = 0.12
interface_quadrature_order = 6  # Gauss points per Duffy coordinate on each planar triangle
sphere_overlay = SphereOverlay(CoordsExt[outer_face_vertices], radius=r,
                               quadrature_order=interface_quadrature_order)
#寻找人工界面处边界二维三角形单元分别与哪个四面体单元对应
# p_dof_inf_int[ii] p_dof_inf_out[ii] V_dof_inf_int[ii] V_dof_inf_out[ii] 为第ii个边界三角形单元所对应的内外四面体单元的自由度
# p_loca_gobal_int[ii] = V_loca_gobal_int[ii]， p_loca_gobal_ext[ii] = V_loca_gobal_ext[ii] 为第ii个边界三角形单元所对应的内外四面体单元的标号
p_loca_gobal_int, p_dof_inf_int = Dof_loca(fes = pfes_int, BND_name='sphere')
p_loca_gobal_out, p_dof_inf_out = Dof_loca(fes = pfes_ext, BND_name='sphere')

V_loca_gobal_int, V_dof_inf_int = Dof_loca(fes = Vfes_int, BND_name='sphere')
V_loca_gobal_out, V_dof_inf_out = Dof_loca(fes = Vfes_ext, BND_name='sphere')
#内部四面体单元个数
el_int_num = len(list(pfes_int.Elements(VOL)))

#由于在生成网格时，先导入内部四面体，再导入外部四面体，所以外部的四面体单元标号应全部加上el_int_num
el_int_tab = p_loca_gobal_int
el_ext_tab = list(map(lambda x: x+el_int_num, p_loca_gobal_out))

#内部边界单元速度节点自由度
V_dof_int = np.array(V_dof_inf_int)

#所有内部单元速度自由度
Vin_dof_num = Vfes_int.ndof

#外部边界单元速度节点自由度，按照排序，加上Vin_dof_num
V_dof_out = np.array(V_dof_inf_out)+Vin_dof_num

#所有外部单元速度自由度
Vout_dof_num = Vfes_ext.ndof

#内部边界单元压力节点自由度
p_dof_int = np.array(p_dof_inf_int)+Vin_dof_num+Vout_dof_num

#所有外部单元速度自由度
pin_dof_num = pfes_int.ndof

#外部边界单元压力节点自由度
p_dof_out = np.array(p_dof_inf_out)+Vin_dof_num+Vout_dof_num+pin_dof_num



el_all = list(mesh_ALL.Elements(VOL))
#构造全1列向量，其元素个数为网格节点数目，目标为加在节点坐标最后，方便计算基函数
one_col = np.ones((len(CoordsExt),1))
CoordsExt_extend = np.concatenate((CoordsExt,one_col), axis=1)
outel_inf_matrix = []
for ii in el_ext_tab:
    outel_inf_matrix.append(np.array([CoordsExt_extend[el_all[ii].vertices[0].nr,:], CoordsExt_extend[el_all[ii].vertices[1].nr,:], \
                                      CoordsExt_extend[el_all[ii].vertices[2].nr,:], CoordsExt_extend[el_all[ii].vertices[3].nr,:]]))
outel_inf_matrix = np.array(outel_inf_matrix)
#顶点基函数的系数矩阵
outcoe_matrix = np.linalg.inv(outel_inf_matrix)





step = 0
Fluid_Eng, Omega_x, Omega_y, Omega_z, T_Set, Total_Eng = [],[],[],[],[],[]
SetNumThreads(configured_threads())

with TaskManager():
    __restore()
    while t_old < T and abs(T-t_old)>1e-10:
        __step_begin()
        start_all_time = time.time()
        t_old += dt
        step += 1
        print(step)

        omega = sqrt(omega_z**2 + omega_y**2 + omega_x**2)
        ro_theta = omega*dt
        nx = omega_x/omega
        ny = omega_y/omega
        nz = omega_z/omega

        R = np.array([[np.cos(ro_theta) + nx**2*(1-np.cos(ro_theta)),     nx*ny*(1-np.cos(ro_theta)) - nz*np.sin(ro_theta),  nx*nz*(1-np.cos(ro_theta)) + ny*np.sin(ro_theta)],
                      [ny*nx*(1-np.cos(ro_theta)) + nz*np.sin(ro_theta),  np.cos(ro_theta) + ny**2*(1-np.cos(ro_theta)),     ny*nz*(1-np.cos(ro_theta)) - nx*np.sin(ro_theta)],
                      [nz*nx*(1-np.cos(ro_theta)) - ny*np.sin(ro_theta),  nz*ny*(1-np.cos(ro_theta)) + nx*np.sin(ro_theta),  np.cos(ro_theta) + nz**2*(1-np.cos(ro_theta))   ]])
        #当前惯性张量
        I_r = R @ I_r @ R.transpose()

        Coord_new = Coord_old @ R.transpose()
        old_coords_dif = Coord_old - Int_Coords
        new_coords_dif = Coord_new - Int_Coords

        deform_old.vec.data = BaseVector(old_coords_dif.flatten('F'))
        deform_new.vec.data = BaseVector(new_coords_dif.flatten('F'))
        Deform_Visual.vec.data = BaseVector(new_coords_dif.flatten('F'))
        new_pos = Coord_new

        #旋转速度n \times (x,y,z)
        ang_vel = new_pos@np.array([[0,nz,-ny],[-nz,0,nx],[ny,-nx,0]])*omega
        w.vec.data = BaseVector(ang_vel.flatten('F'))

        Ori_CoordsInt = Ori_CoordsInt @ R.transpose()
        CoordsInt[Int_ind,:] = Ori_CoordsInt

        # Rebuild spherical overlap patches at the current rigid rotation.
        interface_rule = sphere_overlay.quadrature(CoordsInt[inner_face_vertices])

        #在前一层网格下生成装配列向量
        mesh_ALL.SetDeformation(deform_old)
        Rhs_u_old.Assemble()

        #在当前层网格下生成装配矩阵
        mesh_ALL.SetDeformation(deform_new)
        mesh_In.SetDeformation(Deform_Visual)


        xGamma.components[0].Set(CF((0,-z,y)),definedon=mesh_ALL.Boundaries('rotator'))
        yGamma.components[0].Set(CF((z,0,-x)),definedon=mesh_ALL.Boundaries('rotator'))
        zGamma.components[0].Set(CF((-y,x,0)),definedon=mesh_ALL.Boundaries('rotator'))

        vx_np = np.zeros(all_dof)
        vy_np = np.zeros(all_dof)
        vz_np = np.zeros(all_dof)

        vx_np[:Vfes_all.ndof] = xGamma.vec.FV().NumPy().copy()
        vy_np[:Vfes_all.ndof] = yGamma.vec.FV().NumPy().copy()
        vz_np[:Vfes_all.ndof] = zGamma.vec.FV().NumPy().copy()

        vx = BaseVector(vx_np)
        vy = BaseVector(vy_np)
        vz = BaseVector(vz_np)

        Vx_n.vec.data = volume.velocity_mass_product(Matuv_old, vx)
        Vy_n.vec.data = volume.velocity_mass_product(Matuv_old, vy)
        Vz_n.vec.data = volume.velocity_mass_product(Matuv_old, vz)

        unvxOmen = InnerProduct(U_n.vec,Vx_n.vec)
        unvyOmen = InnerProduct(U_n.vec,Vy_n.vec)
        unvzOmen = InnerProduct(U_n.vec,Vz_n.vec)

        [BilinearForm.Assemble() for BilinearForm in [Rhs_F,B_uv_2,B_vp,B_uq]]
        CoordsInt_extend = np.concatenate((CoordsInt,one_col), axis=1)
        inel_inf_matrix = []
        for ii in el_int_tab:
            inel_inf_matrix.append(np.array([CoordsInt_extend[el_all[ii].vertices[0].nr,:], CoordsInt_extend[el_all[ii].vertices[1].nr,:], \
                                             CoordsInt_extend[el_all[ii].vertices[2].nr,:], CoordsInt_extend[el_all[ii].vertices[3].nr,:]]))
        inel_inf_matrix = np.array(inel_inf_matrix)
        #顶点基函数的系数矩阵
        incoe_matrix = np.linalg.inv(inel_inf_matrix)
        # Integrate one overlap patch at a time using the common gnomonic rule.
        interface_matrix = assemble_spherical_interface(
            interface_rule, incoe_matrix, outcoe_matrix,
            V_dof_int, V_dof_out, p_dof_int, p_dof_out,
            U_n.vec.FV().NumPy(), r, mu, h, all_dof, Basisfunc_value,
            penalty=0)
        print('Start Assemble')
        start_assemble_time = time.time()
        K = combine_interface_and_bulk(interface_matrix, [Matuv_old,
            B_uv_2.mat, B_vp.mat, B_uq.mat, B_Ctrial_q.mat, B_Ctest_p.mat], offsets=volume.offsets)
        print('End Assemble')
        end_assemble_time = time.time()
        print(f"Assemble Time：{end_assemble_time - start_assemble_time}s")

        xBV_np = np.zeros(all_dof)
        xBV_np[:Vfes_all.ndof] = xGamma.vec.FV().NumPy().copy()
        xBDindex = xBV_np.nonzero()[0]
        xBV = BaseVector(xBV_np)
        xBVcol = BaseVector(K*xBV)
        xBVcol_ind = xBVcol.FV().NumPy().nonzero()[0]
        xBVrow = BaseVector(K.T*xBV)
        xBVrow_ind = xBVrow.FV().NumPy().nonzero()[0]

        yBV_np = np.zeros(all_dof)
        yBV_np[:Vfes_all.ndof] = yGamma.vec.FV().NumPy().copy()
        yBDindex = yBV_np.nonzero()[0]
        yBV = BaseVector(yBV_np)
        yBVcol = BaseVector(K*yBV)
        yBVcol_ind = yBVcol.FV().NumPy().nonzero()[0]
        yBVrow = BaseVector(K.T*yBV)
        yBVrow_ind = yBVrow.FV().NumPy().nonzero()[0]


        zBV_np = np.zeros(all_dof)
        zBV_np[:Vfes_all.ndof] = zGamma.vec.FV().NumPy().copy()
        zBDindex = zBV_np.nonzero()[0]
        zBV = BaseVector(zBV_np)
        zBVcol = BaseVector(K*zBV)
        zBVcol_ind = zBVcol.FV().NumPy().nonzero()[0]
        zBVrow = BaseVector(K.T*zBV)
        zBVrow_ind = zBVrow.FV().NumPy().nonzero()[0]

        xxBVcorner = InnerProduct(xBV, xBVcol)
        xyBVcorner = InnerProduct(xBV, yBVcol)
        xzBVcorner = InnerProduct(xBV, zBVcol)

        yxBVcorner = InnerProduct(yBV, xBVcol)
        yyBVcorner = InnerProduct(yBV, yBVcol)
        yzBVcorner = InnerProduct(yBV, zBVcol)

        zxBVcorner = InnerProduct(zBV, xBVcol)
        zyBVcorner = InnerProduct(zBV, yBVcol)
        zzBVcorner = InnerProduct(zBV, zBVcol)

        T_vec = (I_r @ np.array([[omega_x],[omega_y],[omega_z]])).ravel()

        BB_val = np.array([xxBVcorner+I_r[0,0]/dt,           xyBVcorner+I_r[0,1]/dt+T_vec[2],  xzBVcorner+I_r[0,2]/dt-T_vec[1],
                           yxBVcorner+I_r[1,0]/dt-T_vec[2],  yyBVcorner+I_r[1,1]/dt,           yzBVcorner+I_r[1,2]/dt+T_vec[0],
                           zxBVcorner+I_r[2,0]/dt+T_vec[1],  zyBVcorner+I_r[2,1]/dt-T_vec[0],  zzBVcorner+I_r[2,2]/dt])

        print('Start Assemble2')
        start_assemble_time = time.time()
        K = append_rigid_body_block(K,
            np.column_stack([xBVcol.FV().NumPy(), yBVcol.FV().NumPy(), zBVcol.FV().NumPy()]),
            np.vstack([xBVrow.FV().NumPy(), yBVrow.FV().NumPy(), zBVrow.FV().NumPy()]),
            BB_val.reshape(3,3))
        print('End Assemble2')
        end_assemble_time = time.time()
        print(f"Assemble2 Time：{end_assemble_time - start_assemble_time}s")

        print('Start Comput')
        start_comput_time = time.time()

        rhsnp = np.hstack([Rhs_u_old.vec.FV().NumPy()+Rhs_F.vec.FV().NumPy(), np.array([I_r[0,0]/dt*omega_x + I_r[0,1]/dt*omega_y + I_r[0,2]/dt*omega_z + 2*unvxOmen,
                                                                                        I_r[1,0]/dt*omega_x + I_r[1,1]/dt*omega_y + I_r[1,2]/dt*omega_z + 2*unvyOmen,
                                                                                        I_r[2,0]/dt*omega_x + I_r[2,1]/dt*omega_y + I_r[2,2]/dt*omega_z + 2*unvzOmen])])
        rhsval = BaseVector(rhsnp)
        FreeDofs = BitArray(list(fes.FreeDofs())+list([True,True,True]))
        num = BaseVector(linear_solver.solve(K, rhsval.FV().NumPy(), FreeDofs))

        print('End Comput')
        end_comput_time = time.time()
        print(f"Comput Time：{end_comput_time - start_comput_time}s")

        resDiri_val = num.FV().NumPy()

        omega_x = resDiri_val[-3]
        omega_y = resDiri_val[-2]
        omega_z = resDiri_val[-1]

        Newres = resDiri_val[:-3]

        Newres[xBDindex] += omega_x*xBV_np[xBDindex]
        Newres[yBDindex] += omega_y*yBV_np[yBDindex]
        Newres[zBDindex] += omega_z*zBV_np[zBDindex]

        resDiri = BaseVector(Newres)

        U_n.vec.data = BaseVector(resDiri.FV().NumPy()[:Vfes_all.ndof])

        u_in.vec.data = U_n.vec.data[0 : 3*N1_in]
        u_out.vec.data = U_n.vec.data[3*N1_in : 3*N1_in+3*N1_out]
        num_in_ux.vec.data = U_n.vec.data[0 : N1_in]
        num_in_uy.vec.data = U_n.vec.data[N1_in : 2*N1_in]
        num_in_uz.vec.data = U_n.vec.data[2*N1_in : 3*N1_in]
        num_out_ux.vec.data = U_n.vec.data[3*N1_in : 3*N1_in+N1_out]
        num_out_uy.vec.data = U_n.vec.data[3*N1_in+N1_out : 3*N1_in+2*N1_out]
        num_out_uz.vec.data = U_n.vec.data[3*N1_in+2*N1_out : 3*N1_in+3*N1_out]

        num_in_p.vec.data = BaseVector(resDiri.FV().NumPy()[3*N1_in+3*N1_out : 3*N1_in+3*N1_out+N2_in])
        num_out_p.vec.data = BaseVector(resDiri.FV().NumPy()[3*N1_in+3*N1_out+N2_in : 3*N1_in+3*N1_out+N2_in+N2_out])

        end_all_time = time.time()
        print(f"Total Time：{end_all_time - start_all_time}s")
        omega_vec = np.array([[omega_x],[omega_y],[omega_z]])
        rotate_eng = omega_vec.transpose()@I_r@omega_vec

        fluid_eng   = Integrate(InnerProduct(U_n.components[0],U_n.components[0]),mesh_ALL,
                            definedon=mesh_ALL.Materials("mat_int"),element_wise=False)
        fluid_eng  += Integrate(InnerProduct(U_n.components[1],U_n.components[1]),mesh_ALL,
                            definedon=mesh_ALL.Materials("mat_ext"),element_wise=False)

        total_eng = fluid_eng + rotate_eng[0,0]

        Coord_old = Coord_new

        print('fluid eng is {}, omega_x is {}, omega_y is {}, omega_z is {}, total_eng is {}'.format(fluid_eng, omega_x, omega_y, omega_z, total_eng))
        Fluid_Eng.append(fluid_eng)
        Total_Eng.append(total_eng)
        Omega_x.append(omega_x)
        Omega_y.append(omega_y)
        Omega_z.append(omega_z)
        T_Set.append(t_old)
        NumSol_dict = {'t': T_Set, 'fluid_eng': Fluid_Eng, 'omega_x': Omega_x, 'omega_y': Omega_y, 'omega_z': Omega_z, 'total_eng': Total_Eng}
        __checkpoint()
