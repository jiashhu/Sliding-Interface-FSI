"""Affine shape functions and gradients for the fixed-mesh refinement study."""
import numpy as np

def Basisfunc_value(coe_matrix, position, Px, Py, Pz):
    #边界单元对应四面体第一个节点的基函数系数
    coe0 = coe_matrix@np.array([1,0,0,0])
    #将系数扩展为与积分节点匹配的个数
    coe0_all = coe0[position,:]

    coe1 = coe_matrix@np.array([0,1,0,0])
    coe1_all = coe1[position,:]

    coe2 = coe_matrix@np.array([0,0,1,0])
    coe2_all = coe2[position,:]

    coe3 = coe_matrix@np.array([0,0,0,1])
    coe3_all = coe3[position,:]

    #坐标降维
    Px_1d = Px.ravel()
    Py_1d = Py.ravel()
    Pz_1d = Pz.ravel()

    #顶点处基函数在积分节点的取值
    value_V0 = (coe0_all[:,0]*Px_1d + coe0_all[:,1]*Py_1d + coe0_all[:,2]*Pz_1d + coe0_all[:,3]).reshape(-1,1)
    value_V1 = (coe1_all[:,0]*Px_1d + coe1_all[:,1]*Py_1d + coe1_all[:,2]*Pz_1d + coe1_all[:,3]).reshape(-1,1)
    value_V2 = (coe2_all[:,0]*Px_1d + coe2_all[:,1]*Py_1d + coe2_all[:,2]*Pz_1d + coe2_all[:,3]).reshape(-1,1)
    value_V3 = (coe3_all[:,0]*Px_1d + coe3_all[:,1]*Py_1d + coe3_all[:,2]*Pz_1d + coe3_all[:,3]).reshape(-1,1)

    #将取值组装在一起
    value_P = np.hstack((value_V0,value_V1,value_V2,value_V3))
    #将取值组装在一起
    value_press = value_P
    #将中点处基函数在积分节点的取值组装在value_P
    mv_relation = [[3,0],[3,1],[3,2],[0,1],[0,2],[1,2]]
    for relation in mv_relation:
        value = (-0.5*value_P[:,relation[0]]*value_P[:,relation[1]]).reshape(-1,1)
        value_P = np.hstack((value_P,value))
    'value_P = [V0,V1,V2,V3,M0,M1,M2,M3,M4,M5]'

    value_V0x = coe0_all[:,0].reshape(-1,1)
    value_V0y = coe0_all[:,1].reshape(-1,1)
    value_V0z = coe0_all[:,2].reshape(-1,1)
    value_V1x = coe1_all[:,0].reshape(-1,1)
    value_V1y = coe1_all[:,1].reshape(-1,1)
    value_V1z = coe1_all[:,2].reshape(-1,1)
    value_V2x = coe2_all[:,0].reshape(-1,1)
    value_V2y = coe2_all[:,1].reshape(-1,1)
    value_V2z = coe2_all[:,2].reshape(-1,1)
    value_V3x = coe3_all[:,0].reshape(-1,1)
    value_V3y = coe3_all[:,1].reshape(-1,1)
    value_V3z = coe3_all[:,2].reshape(-1,1)

    value_Grad_Px = np.hstack((value_V0x,value_V1x,value_V2x,value_V3x))
    value_Grad_Py = np.hstack((value_V0y,value_V1y,value_V2y,value_V3y))
    value_Grad_Pz = np.hstack((value_V0z,value_V1z,value_V2z,value_V3z))

    mv_relation = [[3,0],[3,1],[3,2],[0,1],[0,2],[1,2]]
    for relation in mv_relation:
        value_x = ( -0.5 * value_Grad_Px[:,relation[0]] * value_P[:,relation[1]] - 0.5 * value_P[:,relation[0]] * value_Grad_Px[:,relation[1]] ).reshape(-1,1)
        value_y = ( -0.5 * value_Grad_Py[:,relation[0]] * value_P[:,relation[1]] - 0.5 * value_P[:,relation[0]] * value_Grad_Py[:,relation[1]] ).reshape(-1,1)
        value_z = ( -0.5 * value_Grad_Pz[:,relation[0]] * value_P[:,relation[1]] - 0.5 * value_P[:,relation[0]] * value_Grad_Pz[:,relation[1]] ).reshape(-1,1)
        value_Grad_Px = np.hstack((value_Grad_Px,value_x))
        value_Grad_Py = np.hstack((value_Grad_Py,value_y))
        value_Grad_Pz = np.hstack((value_Grad_Pz,value_z))

    return value_press, value_P, value_Grad_Px, value_Grad_Py, value_Grad_Pz
